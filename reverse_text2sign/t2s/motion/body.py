"""Collision geometry of a VRM body, measured from its own mesh (v3: hands must not pass through the body, the other arm or
the other hand).

The skinned mesh is read once, at its rest pose. Every vertex belongs to the humanoid bone that moves it most (hair and
accessory bones map to their nearest humanoid ancestor; the hair mesh itself is left out — hands may pass in front of hanging
hair). Two kinds of proxies are built, all in the model frame of rig.py (+Y up, avatar faces −Z, its left = −X):

  * rigid regions (torso = hips · spine · chest · upperChest · shoulders, head = neck · head): in each bone's own frame the
    vertices are cut into horizontal slices (SLICE m) and each slice is replaced by a convex polygon given by its support
    function on K directions. A point's signed distance to a slice = max_k (n_k · p − h_k) — exact inside, a lower bound
    outside; negative = inside the body. Clothing that is skinned to the torso (a jacket, a collar) is part of the torso.
  * capsules for the limbs: upper arm, forearm (radius = the mesh's own 75th-percentile distance from the bone line), and per
    hand a palm capsule + one capsule per finger segment.

Everything is vectorised over frames; a 10 s sentence (≈ 250 frames) is checked in a few milliseconds.
"""
from __future__ import annotations

import json
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import paths
from .rig import FINGERS, SEGS, SIDES, Rig, get_rig

SLICE = 0.015                      # m, slice height of the rigid regions
K = 24                             # directions of the slice polygons
CULL = 0.12                        # m: points farther than this from a region's bounding sphere are not evaluated
TORSO = ["hips", "spine", "chest", "upperChest", "leftShoulder", "rightShoulder", "leftUpperLeg", "rightUpperLeg"]
HEAD = ["neck", "head"]
_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _glb(path):
    b = Path(path).read_bytes()
    cl = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + cl])
    off = 20 + cl
    bl = struct.unpack("<I", b[off:off + 4])[0]
    return j, b[off + 8:off + 8 + bl]


def _accessor(j, binc, i):
    a = j["accessors"][i]
    v = j["bufferViews"][a["bufferView"]]
    dt = np.dtype(_CT[a["componentType"]])
    nc = _NC[a["type"]]
    start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = v.get("byteStride") or dt.itemsize * nc
    n = a["count"]
    raw = np.frombuffer(binc, np.uint8, count=stride * (n - 1) + dt.itemsize * nc, offset=start)
    out = np.lib.stride_tricks.as_strided(raw, shape=(n, nc * dt.itemsize), strides=(stride, 1)).copy().view(dt).reshape(n, nc)
    if a.get("normalized") and dt.kind in "iu":
        out = out.astype(np.float32) / np.iinfo(dt).max
    return out


def _node_world(j):
    from scipy.spatial.transform import Rotation as R
    nodes = j["nodes"]
    par = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    memo = {}

    def world(i):
        if i in memo:
            return memo[i]
        n = nodes[i]
        if "matrix" in n:
            M = np.array(n["matrix"], float).reshape(4, 4).T
        else:
            M = np.eye(4)
            M[:3, :3] = R.from_quat(n.get("rotation", [0, 0, 0, 1])).as_matrix() * np.array(n.get("scale", [1, 1, 1]), float)
            M[:3, 3] = n.get("translation", [0, 0, 0])
        p = par.get(i)
        memo[i] = M if p is None else world(p) @ M
        return memo[i]
    return world, par


def mesh_vertices(vrm_path):
    """skinned rest-pose vertices [N,3] (model frame of rig.py) and the humanoid bone that moves each one most."""
    j, binc = _glb(vrm_path)
    world, par = _node_world(j)
    ext = j["extensions"]
    if "VRM" in ext:
        hb = {x["bone"]: x["node"] for x in ext["VRM"]["humanoid"]["humanBones"]}
        flip = np.array([1.0, 1, 1])
    else:
        from .rig import FROM_VRM1
        hb = {FROM_VRM1.get(k, k): v["node"] for k, v in ext["VRMC_vrm"]["humanoid"]["humanBones"].items()}
        flip = np.array([-1.0, 1, -1])
    node2bone = {v: k for k, v in hb.items()}

    def humanoid(i):
        while i is not None and i not in node2bone:
            i = par.get(i)
        return node2bone.get(i)
    V, Bn = [], []
    for ni, n in enumerate(j["nodes"]):
        if "mesh" not in n or "skin" not in n:
            continue
        mesh = j["meshes"][n["mesh"]]
        name = (mesh.get("name") or n.get("name") or "").lower()
        if "hair" in name:
            continue
        skin = j["skins"][n["skin"]]
        joints = skin["joints"]
        ibm = (_accessor(j, binc, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
               if "inverseBindMatrices" in skin else np.repeat(np.eye(4)[None], len(joints), 0))
        J = np.stack([world(jn) @ ibm[k] for k, jn in enumerate(joints)])            # [J,4,4]
        jbone = [humanoid(jn) for jn in joints]
        for prim in mesh["primitives"]:
            at = prim["attributes"]
            if "JOINTS_0" not in at:
                continue
            P = _accessor(j, binc, at["POSITION"]).astype(np.float64)
            Ji = _accessor(j, binc, at["JOINTS_0"]).astype(int)
            Wt = _accessor(j, binc, at["WEIGHTS_0"]).astype(np.float64)
            Ph = np.concatenate([P, np.ones((len(P), 1))], 1)
            out = np.zeros((len(P), 3))
            for c in range(4):
                M = J[Ji[:, c]]
                out += Wt[:, c:c + 1] * np.einsum("nij,nj->ni", M, Ph)[:, :3]
            # the bone of a vertex = the humanoid bone that carries the most weight (several joints may map to one bone)
            score = {}
            for c in range(4):
                b = np.array([jbone[x] or "" for x in Ji[:, c]])
                for u in np.unique(b):
                    score.setdefault(u, np.zeros(len(P)))
                    score[u] += np.where(b == u, Wt[:, c], 0)
            names = list(score)
            best = np.array(names)[np.argmax(np.stack([score[u] for u in names], 1), 1)]
            V.append(out * flip); Bn.append(best)
    return np.concatenate(V), np.concatenate(Bn)


class _Region:
    """slice polygons of one rigid bone, in its local frame (rest offsets)."""

    def __init__(self, pts):
        lo, hi = pts.min(0), pts.max(0)
        self.c = 0.5 * (lo + hi)                                                  # bounding sphere (culling far points)
        self.rho = float(np.linalg.norm(pts - self.c, axis=1).max())
        ang = np.linspace(0, 2 * np.pi, K, endpoint=False)
        self.N = np.stack([np.cos(ang), np.sin(ang)], 1)                         # [K,2] in (x, z)
        y = pts[:, 1]
        self.y0 = float(y.min())
        nb = max(1, int(np.ceil((y.max() - self.y0) / SLICE)))
        H = np.full((nb, K), np.nan)
        for i in range(nb):
            lo, hi = self.y0 + i * SLICE, self.y0 + (i + 1) * SLICE
            m = (y >= lo - 0.005) & (y <= hi + 0.005)
            if m.sum() >= 6:
                H[i] = (pts[m][:, [0, 2]] @ self.N.T).max(0)
        ok = np.isfinite(H).all(1)
        if not ok.any():
            self.H = None
            return
        idx = np.flatnonzero(ok)                                                # empty slices: nearest filled one
        for i in np.flatnonzero(~ok):
            H[i] = H[idx[np.argmin(np.abs(idx - i))]]
        self.H, self.nb = H, nb

    def sd(self, p, normal=False):
        """signed distance (m, negative inside) of local points p [...,3]; normal=True also returns the outward direction
        (local, unit): the normal of the polygon side that is closest (inside) / farthest (outside), blended with the
        vertical above / below the region."""
        if self.H is None:
            d = np.full(p.shape[:-1], np.inf)
            return (d, np.zeros(p.shape)) if normal else d
        k = np.floor((p[..., 1] - self.y0) / SLICE).astype(int)
        inside_y = (k >= 0) & (k < self.nb)
        kc = np.clip(k, 0, self.nb - 1)
        d = (p[..., [0, 2]] @ self.N.T) - self.H[kc]                          # [...,K]
        out = d.max(-1)
        # above / below the region: distance to the nearest cap (keeps the field continuous at the ends)
        dy = np.where(k < 0, self.y0 - p[..., 1], np.where(k >= self.nb, p[..., 1] - (self.y0 + self.nb * SLICE), 0.0))
        sd = np.where(inside_y, out, np.sqrt(np.maximum(out, 0) ** 2 + dy ** 2))
        if not normal:
            return sd
        nk = self.N[d.argmax(-1)]                                                # [...,2]
        n = np.stack([nk[..., 0], np.zeros(nk.shape[:-1]), nk[..., 1]], -1)
        n[..., 1] = np.where(k < 0, -1.0, np.where(k >= self.nb, 1.0, 0.0)) * (np.maximum(out, 0) < 1e-9) + n[..., 1]
        return sd, n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def seg_dist(p, a, b):
    """distance of points p [...,3] to segments a→b [...,3] (broadcast) and the segment parameter."""
    ab = b - a
    u = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + ab * u[..., None]), axis=-1), u


class Body:
    """collision proxies of one character (see module docstring)."""

    def __init__(self, vrm_path=None, rig: Rig | None = None):
        vrm_path = Path(vrm_path or (paths.AVATAR if paths.AVATAR.exists() else paths.AVATAR_SRC))
        self.rig = rig or Rig(vrm_path)
        V, Bn = mesh_vertices(vrm_path)
        self.regions = {}
        self.group = {}
        for grp, bones in (("torso", TORSO), ("head", HEAD)):
            for b in bones:
                if b not in self.rig.rest:
                    continue
                m = Bn == b
                if m.sum() < 30:
                    continue
                r = _Region(V[m] - self.rig.rest[b])
                if r.H is not None:
                    self.regions[b] = r
                    self.group[b] = grp
        # limb radii from the mesh (75th percentile distance from the bone line — sleeves included)
        self.radius = {}
        for s in SIDES:
            for a, c in (("UpperArm", "LowerArm"), ("LowerArm", "Hand")):
                m = Bn == f"{s}{a}"
                A, C = self.rig.rest[f"{s}{a}"], self.rig.rest[f"{s}{c}"]
                if m.sum() >= 20:
                    d, u = seg_dist(V[m], A, C)
                    keep = (u > 0.15) & (u < 0.85)
                    self.radius[f"{s}{a}"] = float(np.percentile(d[keep], 75)) if keep.sum() > 10 else 0.04
                else:
                    self.radius[f"{s}{a}"] = 0.04
            m = Bn == f"{s}Hand"
            pw = np.linalg.norm(self.rig.rest[f"{s}IndexProximal"] - self.rig.rest[f"{s}LittleProximal"])
            if m.sum() >= 20:                                     # palm thickness: spread of the hand vertices along the normal
                self.radius[f"{s}Palm"] = float(np.clip(np.percentile(np.abs(V[m][:, 1] - self.rig.rest[f"{s}Hand"][1]), 75),
                                                        0.008, 0.03))
            else:
                self.radius[f"{s}Palm"] = 0.015
            self.radius[f"{s}PalmWidth"] = float(pw / 2)
            fr = []
            for f in FINGERS:
                for g in SEGS:
                    m = Bn == f"{s}{f}{g}"
                    if m.sum() >= 8:
                        nxt = f"{s}{f}{SEGS[SEGS.index(g) + 1]}" if g != "Distal" else f"{s}{f}Tip"
                        d, _ = seg_dist(V[m], self.rig.rest[f"{s}{f}{g}"], self.rig.rest[nxt])
                        fr.append(np.percentile(d, 60))
            self.radius[f"{s}Finger"] = float(np.clip(np.median(fr), 0.005, 0.014)) if fr else 0.008

    # ------------------------------------------------------------------ queries
    def region_names(self):
        return list(self.regions)

    def frames(self, fk, groups=("torso", "head"), idx=None):
        """per region: (name, position [T,3], world→local matrix [T,3,3]) from rig.fk output (idx: a subset of frames)."""
        out = []
        for b, reg in self.regions.items():
            if self.group[b] not in groups or b not in fk:
                continue
            pos, rot = fk[b]
            Rm = rot.as_matrix()
            if idx is not None:
                pos, Rm = pos[idx], Rm[idx]
            out.append((b, pos, np.transpose(Rm, (0, 2, 1))))
        return out

    def body_sd(self, fk, P, groups=("torso", "head"), normal=False, frames=None):
        """signed distance [T, P] of world points P [T, P, 3] to the union of the rigid regions (fk: rig.fk(...) incl. those
        bones, or `frames` from self.frames) and the index of the closest region per point; normal=True adds the outward world
        direction [T, P, 3]."""
        frames = frames if frames is not None else self.frames(fk, groups)
        best = np.full(P.shape[:2], np.inf)
        which = np.full(P.shape[:2], -1)
        nrm = np.zeros(P.shape) if normal else None
        names = list(self.regions)
        for b, pos, Rinv in frames:
            if self.group[b] not in groups:
                continue
            reg = self.regions[b]
            L = np.matmul(P - pos[:, None], np.transpose(Rinv, (0, 2, 1)))     # world → bone-local
            far = np.linalg.norm(L - reg.c, axis=-1) - reg.rho                 # lower bound of the distance
            near = far < CULL
            if not near.any():
                continue
            d = np.where(near, np.inf, far)
            if normal:
                dn, nl = reg.sd(L[near], normal=True)
                d[near] = dn
                nf = np.zeros(P.shape)
                nf[near] = nl
                nw = np.matmul(nf, Rinv)                                    # local → world (Rinv is orthonormal)
            else:
                d[near] = reg.sd(L[near])
            upd = d < best
            best = np.where(upd, d, best)
            which = np.where(upd, names.index(b), which)
            if normal:
                nrm = np.where(upd[..., None], nw, nrm)
        return (best, which, nrm) if normal else (best, which)


@lru_cache(maxsize=8)
def get_body(path=None):
    """the library avatar's body (path None) or any character's, cached."""
    return Body(path, get_rig(path) if path is None else Rig(path))


_BY_RIG: dict = {}


def body_for(rig: Rig):
    """the Body of a character given its Rig (a fitted character: the rig the motion was fitted to)."""
    key = id(rig)
    if key not in _BY_RIG:
        _BY_RIG[key] = (rig, Body(rig.path, rig))         # the rig is kept alive with its body, so its id stays unique
    return _BY_RIG[key][1]


# ---------------------------------------------------------------------- hand / arm sample points
def hand_points(side):
    """bone names whose world positions sample a hand: wrist, every finger joint and tip."""
    return [f"{side}Hand"] + [f"{side}{f}{g}" for f in FINGERS for g in SEGS + ["Tip"]]


def fk_names():
    names = []
    for s in SIDES:
        names += [f"{s}UpperArm", f"{s}LowerArm"] + hand_points(s)
    return names + TORSO + HEAD


ARM_U = ((0.8, 1.0), (0.0, 0.25, 0.5, 0.75, 0.9))       # samples along the upper arm (the elbow end; nearer the shoulder an arm
#                                                            hanging at the side touches the torso by nature) and the forearm


def arm_points(fk, side, E=None, W=None):
    """sample points [T, 8, 3] of one arm: the elbow half of the upper arm and the forearm (E / W: replacement elbow / wrist)."""
    S = fk[f"{side}UpperArm"][0]
    E = fk[f"{side}LowerArm"][0] if E is None else E
    W = fk[f"{side}Hand"][0] if W is None else W
    return np.stack([S + (E - S) * u for u in ARM_U[0]] + [E + (W - E) * u for u in ARM_U[1]], 1)
