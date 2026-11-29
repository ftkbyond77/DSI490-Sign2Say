"""v3 motion integrity — hands that vanish into the body, into each other, and fingers that vanish (result_v3.md §2).

Measured on the avatar's own geometry (t2s/motion/body.py: slice polygons of the torso / head mesh, capsules for arms, palms and
finger segments), per frame, for the library clips (stroke frames) and for composed sentences:

  torso_hand   a hand point (wrist, finger joints, tips) more than TOL inside the torso (clothes included)
  torso_arm    an arm point (lower upper arm, elbow → wrist) inside the torso / thighs  (the "arm stuck in the jacket" case)
  head_hand    a hand point more than TOL inside the head / neck
  hand_hand    a point of one hand more than TOL inside the other hand (palm or finger capsules)
  hand_arm     a point of one hand inside the other forearm
  finger_palm  a finger tip / distal joint inside its own palm (a curl past the palm surface: the finger disappears)
  finger_hyper a finger bent backwards (MCP > 35° hyper-extension) or sideways (|abduction| > 30°, through its neighbour)
  thumb_palm   the thumb tip inside the palm or crossing through the index finger
  finger_cross two neighbouring fingers through each other (centre lines closer than one finger radius)
  hand_dead    an untracked hand shown as the avatar's T-pose hand (all finger joints at identity: straight, thumb out)
Penetration depth is reported too (cm, the 95th percentile of the deepest point per offending frame).
"""
from __future__ import annotations

import csv

import numpy as np
from scipy.spatial.transform import Rotation as R

from .. import paths
from ..motion.body import Body, arm_points, get_body, hand_points, seg_dist
from ..motion.rig import BONE_INDEX, FINGERS, SEGS, SIDES

TOL = 0.01                     # m inside a surface before it counts (skinning / proxy tolerance)
ARM_R = 0.5                    # an arm point counts from half the sleeve radius inside (a sleeve may squash against the body)


def _fk(rig, q):
    names = [n for n in dict.fromkeys(
        [f"{s}{b}" for s in SIDES for b in ("UpperArm", "LowerArm")] + sum([hand_points(s) for s in SIDES], []) +
        ["hips", "spine", "chest", "upperChest", "leftShoulder", "rightShoulder", "leftUpperLeg", "rightUpperLeg", "neck", "head"]) if n in rig.rest]
    return rig.fk(np.asarray(q, np.float64), names)


def hand_capsules(fk, side):
    """capsule segments (a [T,S,3], b [T,S,3]) of one hand: palm (wrist → index / middle / little MCP) + every finger segment."""
    A, Bv = [], []
    w = fk[f"{side}Hand"][0]
    for f in ("Index", "Middle", "Ring", "Little"):
        A.append(w); Bv.append(fk[f"{side}{f}Proximal"][0])
    for f in FINGERS:
        chain = [f"{side}{f}{g}" for g in SEGS] + [f"{side}{f}Tip"]
        for a, b in zip(chain[:-1], chain[1:]):
            A.append(fk[a][0]); Bv.append(fk[b][0])
    return np.stack(A, 1), np.stack(Bv, 1), 4                      # first 4 = palm


def capsule_depth(P, A, B, radii):
    """max penetration depth [T, P] of points P [T,P,3] into capsules (A,B [T,S,3], radii [S])."""
    d, _ = seg_dist(P[:, :, None], A[:, None], B[:, None])          # [T,P,S]
    return (radii[None, None] - d).max(-1)


def finger_angles(q, side):
    """per non-thumb finger: MCP flexion (+ = towards the palm) and abduction (deg) [T,4] each, from the local rotations."""
    sgn = 1.0 if side == "left" else -1.0
    r0 = np.array([-sgn, 0, 0.0])                                  # rest direction of the fingers (left hand points −X)
    pn = np.array([0, -1.0, 0])                                    # palm normal at rest (palms down)
    ax = np.array([0, 0, sgn])                                     # hinge (flexion) axis
    fl, ab = [], []
    for f in ("Index", "Middle", "Ring", "Little"):
        d = R.from_quat(np.asarray(q[:, BONE_INDEX[f"{side}{f}Proximal"]], np.float64)).apply(r0)
        fl.append(np.degrees(np.arctan2(d @ pn, d @ r0)))
        ab.append(np.degrees(np.arcsin(np.clip(d @ ax, -1, 1))))
    return np.stack(fl, 1), np.stack(ab, 1)


def frame_flags(q, body: Body | None = None):
    """per frame boolean flags + depths (dict of [T] arrays) for one motion q [T, B, 4]."""
    body = body or get_body()
    rig = body.rig
    q = np.asarray(q, np.float64)
    T = len(q)
    fk = _fk(rig, q)
    out = {}
    hp = {s: np.stack([fk[n][0] for n in hand_points(s)], 1) for s in SIDES}           # [T,21,3]
    rf = body.radius["leftFinger"]
    for grp, key in (("torso", "torso_hand"), ("head", "head_hand")):
        dep = np.zeros(T)
        for s in SIDES:
            sd, _ = body.body_sd(fk, hp[s], groups=(grp,))
            dep = np.maximum(dep, (rf - sd).max(1))
        out[key] = dep
    dep = np.zeros(T)
    for s in SIDES:
        sd, _ = body.body_sd(fk, arm_points(fk, s), groups=("torso",))
        dep = np.maximum(dep, (ARM_R * body.radius[f"{s}LowerArm"] - sd).max(1))       # sleeve centre-line well inside
    out["torso_arm"] = dep
    # hand ↔ hand / hand ↔ other forearm
    dep_h, dep_a = np.zeros(T), np.zeros(T)
    for s, o in (("left", "right"), ("right", "left")):
        A, Bv, npalm = hand_capsules(fk, o)
        rad = np.r_[np.full(npalm, body.radius[f"{o}Palm"] * 0.6), np.full(A.shape[1] - npalm, body.radius[f"{o}Finger"])]
        P = hp[s][:, 1:]                                                                 # finger joints / tips of hand s
        dep_h = np.maximum(dep_h, (capsule_depth(P, A, Bv, rad) + 0 * rf).max(1))
        E, W = fk[f"{o}LowerArm"][0], fk[f"{o}Hand"][0]
        d, u = seg_dist(hp[s], E[:, None], W[:, None])
        inner = (u > 0.1) & (u < 0.85)
        dep_a = np.maximum(dep_a, np.where(inner, 0.8 * body.radius[f"{o}LowerArm"] - d, -1).max(1))
    out["hand_hand"], out["hand_arm"] = dep_h, dep_a
    # fingers: own palm, hyper-extension / sideways, thumb through the palm
    fp, fh, tp = np.zeros(T, bool), np.zeros(T, bool), np.zeros(T, bool)
    for s in SIDES:
        sgn = 1.0 if s == "left" else -1.0
        hpos, hrot = fk[f"{s}Hand"]
        loc = lambda n: hrot.inv().apply(fk[n][0] - hpos) * np.array([sgn, 1, 1])      # noqa: E731 — left-hand frame
        mcp_x = float(loc(f"{s}MiddleProximal")[0].mean()) if T else -0.07
        for f in ("Index", "Middle", "Ring", "Little"):
            for n in (f"{s}{f}Tip", f"{s}{f}Distal"):
                L = loc(n)
                fp |= (L[:, 0] < -0.012) & (L[:, 0] > mcp_x + 0.004) & (L[:, 1] > -0.012) & (L[:, 1] < 0.02) & \
                      (L[:, 2] > -0.03) & (L[:, 2] < 0.04)
        fl, ab = finger_angles(q, s)
        fh |= (fl < -35).any(1) | (np.abs(ab) > 30).any(1)
        L = loc(f"{s}ThumbTip")
        tp |= (L[:, 0] < -0.01) & (L[:, 0] > mcp_x) & (L[:, 1] > -0.008) & (L[:, 1] < 0.02) & (L[:, 2] > -0.025) & (L[:, 2] < 0.04)
    out["finger_palm"], out["finger_hyper"], out["thumb_palm"] = fp, fh, tp
    # neighbouring fingers through each other (centre lines closer than one finger radius), untracked T-pose hand
    fc, hd = np.zeros(T, bool), np.zeros(T, bool)
    from ..motion.hands import dead_frames
    for s in SIDES:
        rf = body.radius[f"{s}Finger"]
        for f1, f2 in (("Index", "Middle"), ("Middle", "Ring"), ("Ring", "Little")):
            ch1 = [fk[f"{s}{f1}{g}"][0] for g in ("Intermediate", "Distal", "Tip")]
            ch2 = [fk[f"{s}{f2}{g}"][0] for g in ("Intermediate", "Distal", "Tip")]
            pts = np.stack(ch1 + [0.5 * (ch1[0] + ch1[1]), 0.5 * (ch1[1] + ch1[2])], 1)
            for a, b in zip(ch2[:-1], ch2[1:]):
                d, _ = seg_dist(pts, a[:, None], b[:, None])
                fc |= (d < rf).any(1)
        hd |= dead_frames(q, s)
    out["finger_cross"], out["hand_dead"] = fc, hd
    return out


DEPTH_KEYS = ["torso_hand", "torso_arm", "head_hand", "hand_hand", "hand_arm"]
BOOL_KEYS = ["finger_palm", "finger_hyper", "thumb_palm", "finger_cross", "hand_dead"]


def summarise(flags, mask=None):
    """fraction of frames per failure (mask: frames to count) + depth p95 (cm) of offending frames."""
    T = len(flags["torso_hand"])
    mask = np.ones(T, bool) if mask is None else mask
    n = max(int(mask.sum()), 1)
    out = {}
    for k in DEPTH_KEYS:
        bad = (flags[k] > TOL) & mask
        out[k] = bad.sum() / n
        out[k + "_cm"] = float(np.percentile(flags[k][bad], 95) * 100) if bad.any() else 0.0
    for k in BOOL_KEYS:
        out[k] = (flags[k] & mask).sum() / n
    return out


def library_scan(lib=None, keys=None, body=None, limit=None, seed=0):
    """every clip's stroke frames → per-clip fractions (DataFrame)."""
    import pandas as pd
    from ..motion.library import Library
    lib = lib or Library()
    body = body or get_body()
    keys = list(keys or lib.clips)
    if limit and limit < len(keys):
        keys = list(np.random.default_rng(seed).choice(keys, limit, replace=False))
    rows = []
    for k in keys:
        q, _, info = lib.get(k)
        a, b = info.get("stroke") or info["core"]
        fl = frame_flags(q[a:b], body)
        rows.append(dict(key=k, frames=b - a, dataset=info.get("dataset"), **summarise(fl)))
    return pd.DataFrame(rows)


def sentence_scan(engine, body=None, lang="th", fit=None, texts=None, collide=True):
    """tests/conversation.tsv (phrasebook off) composed → per-sentence fractions, split stroke / transition frames."""
    import pandas as pd
    from ..motion.codec import decode
    body = body or get_body()
    if texts is None:
        texts = [r["text"] for r in csv.DictReader(open(paths.HERE / "tests" / "conversation.tsv", encoding="utf-8"), delimiter="\t")
                 if r["lang"] == lang]
    rows = []
    for t in texts:
        ir, mo = engine.run(t, phrasebook=False, fit=fit, collide=collide)
        q, _ = decode(mo)
        fl = frame_flags(q, body)
        st = np.zeros(len(q), bool)
        for s in mo["segments"]:
            if s["kind"] != "transition":
                st[s["start"]:s["end"]] = True
        row = dict(text=t, frames=len(q))
        row.update({f"{k}": v for k, v in summarise(fl).items()})
        row.update({f"{k}@trans": v for k, v in summarise(fl, ~st).items() if not k.endswith("_cm")})
        rows.append(row)
    return pd.DataFrame(rows)
