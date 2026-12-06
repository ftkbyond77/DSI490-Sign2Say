"""Collision repair of a composed timeline (v3): hands and arms stay outside the body, hands do not pass through each other.

Why it is needed (result_v3.md §2): the motion is recorded on real signers and retargeted to an avatar with other proportions and
a bulky jacket. On the avatar (1) a hand made AT the chest / belly ends up inside it (MediaPipe depth is relative; the avatar's
torso is deeper than the signer's), (2) the passive hand that hangs at the signer's side lands inside the avatar's wider hips /
jacket, often with the forearm through the side of the torso (the "hand missing, only the fingers stick out" picture), (3) two
hands in contact interpenetrate. Synthesised transitions can sweep a hand through the body as well. None of this shows in the 2D
fidelity numbers — it is a 3D, body-specific problem, so it is solved on the character's own mesh (t2s/motion/body.py), after
composition and after fitting to the chosen character.

Per frame and side the arm is re-solved with two free parameters, everything else fixed:
  * a wrist offset Δ (the hand translates rigidly — its world orientation and the handshape are kept), pushed out along the
    body's outward normal until every hand point is at the surface (a hand that touches the chest still touches it);
  * the elbow swivel about the shoulder → wrist axis, searched over ±SWIVEL_MAX together with a small move of the wrist away
    from the body (PUSH); a 10° swivel step costs as much as SWIVEL_COST m of remaining penetration and a 4 cm wrist move about
    the same, so the arm is freed by the least visible change (an elbow swung out to the side reads as arms akimbo); an arm that
    nothing frees pushes its wrist out further.
Hand ↔ hand: both hands move apart (half each) along the depth-weighted mean contact normal, repeated HAND_ITERS times
(interlocking fingers make the single deepest point flip direction); hand ↔ other forearm: the hand moves out.
The corrections are then made continuous in time: each component is raised to a ramped max-envelope (a correction needed at frame
t is already partly there RAMP frames before and after — at most RATE_M m / RATE_DEG ° per frame) and lightly smoothed, so they
ease in and out instead of popping; a last pass fills what the smoothing gave back. The arm rotations are then written by two-bone
IK in the original elbow plane (as fit.py). Frames that need nothing are returned bit-identical — except that, as a last safety
net, an arm / wrist bone turning faster than MAX_STEP in one frame (a pop) is rate-limited (limit_steps).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from .body import ARM_U, Body, hand_points
from .rig import BONE_INDEX, SIDES

ARM_R = 0.6               # arm points: allowed inside the body up to (1 − ARM_R) × sleeve radius (cloth squashes)
WRIST_R = 0.02            # m, wrist (glove cuff) radius
TOL = 0.004               # m, penetration below this is left alone
SWIVEL_MAX = np.deg2rad(50)
SWIVEL_STEP = np.deg2rad(10)
SWIVEL_COST = 0.006       # m of penetration that one 10° step of elbow swivel is worth
PUSH = (0.0, 0.02, 0.04, 0.06)   # m: candidate wrist moves away from the body when an arm is inside it
PUSH_COST = 0.15          # m of penetration per m of that move (4 cm ≈ one 10° swivel step)
RATE_M = 0.012            # m per frame: fastest a wrist correction may grow / fade (0.3 m/s at 25 fps)
RATE_DEG = 5.0            # ° per frame for the swivel
HAND_ITERS = 4            # inner separation steps of two touching hands
ITERS = 2                 # sweeps before smoothing (3 measured no better on 169 sentences, 20 % slower)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _swing(a, b):
    """minimal rotations taking unit vectors a → b (rows)."""
    c = np.cross(a, b)
    s = np.linalg.norm(c, axis=-1)
    d = np.einsum("ij,ij->i", a, b)
    ang = np.arctan2(s, d)
    axis = c / np.maximum(s, 1e-12)[:, None]
    flip = (s < 1e-9) & (d < 0)
    if flip.any():
        alt = np.cross(a[flip], np.array([0.0, 1.0, 0.0]))
        alt[np.linalg.norm(alt, axis=-1) < 1e-6] = [1.0, 0.0, 0.0]
        axis[flip] = _unit(alt)
    return R.from_rotvec(axis * ang[:, None])


def _ramp_env(x, rate):
    """smallest signal ≥ |x| (per sign) whose slope is ≤ rate per frame: env(t) = max_s (x(s) − rate·|t − s|), positive and
    negative parts separately, per column. x [T] or [T, C]."""
    one = x.ndim == 1
    X = x[:, None] if one else x
    out = np.zeros_like(X)
    for sgn in (1.0, -1.0):
        p = np.maximum(sgn * X, 0)
        f = p.copy()
        for t in range(1, len(p)):                                  # forward and backward passes = the distance transform
            f[t] = np.maximum(f[t], f[t - 1] - rate)
        for t in range(len(p) - 2, -1, -1):
            f[t] = np.maximum(f[t], f[t + 1] - rate)
        out += sgn * f
    return out[:, 0] if one else out


def _continuous(x, rate):
    return gaussian_filter1d(_ramp_env(x, rate), 1.0, axis=0, mode="nearest")


class _Arm:
    """one arm's fixed data for the frames being solved (idx: the frames of a sub-problem)."""

    def __init__(self, body: Body, fk, side):
        rig = body.rig
        self.side = side
        self.S = fk[f"{side}UpperArm"][0]
        self.E = fk[f"{side}LowerArm"][0]
        self.W = fk[f"{side}Hand"][0]
        self.la = float(np.linalg.norm(rig.offset(f"{side}LowerArm")))
        self.lb = float(np.linalg.norm(rig.offset(f"{side}Hand")))
        names = hand_points(side)
        P = np.stack([fk[n][0] for n in names], 1)
        palm = 0.5 * (fk[f"{side}Hand"][0] + fk[f"{side}MiddleProximal"][0])
        self.H = np.concatenate([P, palm[:, None]], 1) - self.W[:, None]          # hand points relative to the wrist (rigid)
        rf = body.radius[f"{side}Finger"]
        self.r_hand = np.r_[WRIST_R, np.full(P.shape[1] - 1, rf), body.radius[f"{side}Palm"] * 0.5]
        self.r_arm = np.r_[np.full(len(ARM_U[0]), ARM_R * body.radius[f"{side}UpperArm"]),
                           np.full(len(ARM_U[1]), ARM_R * body.radius[f"{side}LowerArm"])]
        u = _unit(self.W - self.S)
        self.pole = (self.E - self.S) - np.einsum("ij,ij->i", self.E - self.S, u)[:, None] * u

    def solve(self, delta, swivel, idx=slice(None)):
        """elbow and wrist [n,3] for a wrist offset [n,3] and elbow swivel [n] (rad) on the frames idx."""
        S, Wo, pole = self.S[idx], self.W[idx], self.pole[idx]
        v = Wo + delta - S
        dist = np.clip(np.linalg.norm(v, axis=1), abs(self.la - self.lb) + 1e-4, (self.la + self.lb) * (1 - 1e-4))
        u = _unit(v)
        W = S + u * dist[:, None]
        p = pole - np.einsum("ij,ij->i", pole, u)[:, None] * u
        weak = np.linalg.norm(p, axis=1) < 1e-6
        if weak.any():
            alt = np.array([0.0, -1.0, 0.3])
            p[weak] = alt - (u[weak] @ alt)[:, None] * u[weak]
        n = _unit(p)
        n = n * np.cos(swivel)[:, None] + np.cross(u, n) * np.sin(swivel)[:, None]
        x = (self.la ** 2 - self.lb ** 2 + dist ** 2) / (2 * dist)
        h = np.sqrt(np.maximum(self.la ** 2 - x ** 2, 0.0))
        return S + u * x[:, None] + n * h[:, None], W

    def arm_pts(self, E, W, idx=slice(None)):
        S = self.S[idx]
        return np.stack([S + (E - S) * u for u in ARM_U[0]] + [E + (W - E) * u for u in ARM_U[1]], 1)


def _capsules(arm: _Arm, W, body, idx=slice(None)):
    """capsules of a hand at wrist W (frames idx): palm (wrist → 4 knuckles) + finger segments; returns A, B [T,S,3], radii [S]."""
    H = arm.H[idx]                      # rows: 0 wrist, then per finger (Thumb … Little) Proximal, Intermediate, Distal, Tip; last palm
    A, Bv, r = [], [], []
    rp = body.radius[f"{arm.side}Palm"] * 0.5
    rf = body.radius[f"{arm.side}Finger"]
    for f in range(1, 5):
        A.append(H[:, 0]); Bv.append(H[:, 1 + 4 * f]); r.append(rp)
    for f in range(5):
        for g in range(3):
            A.append(H[:, 1 + 4 * f + g]); Bv.append(H[:, 2 + 4 * f + g]); r.append(rf)
    return np.stack(A, 1) + W[:, None], np.stack(Bv, 1) + W[:, None], np.array(r)


def _capsule_pen_all(P, A, B, r):
    """per point: deepest penetration [T,P] into any capsule and its outward direction [T,P,3]."""
    ab = (B - A)[:, None]
    ap = P[:, :, None] - A[:, None]
    u = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    v = P[:, :, None] - (A[:, None] + ab * u[..., None])
    dep = r[None, None] - np.linalg.norm(v, axis=-1)                              # [T,P,S]
    k = dep.argmax(-1)
    best = np.take_along_axis(dep, k[..., None], -1)[..., 0]
    vv = np.take_along_axis(v, k[..., None, None], 2)[:, :, 0]
    return best, _unit(vv)


class Solver:
    def __init__(self, q, body: Body):
        self.body = body
        self.rig = rig = body.rig
        self.q = np.array(q, np.float64)
        T = self.T = len(self.q)
        names = [n for n in dict.fromkeys(
            [f"{s}{b}" for s in SIDES for b in ("UpperArm", "LowerArm", "Hand", "MiddleProximal")] +
            sum([hand_points(s) for s in SIDES], []) + list(body.regions) + [rig.parent[f"{s}UpperArm"] for s in SIDES])
            if n in rig.rest]
        self.fk = rig.fk(self.q, names)
        self.frames = body.frames(self.fk)
        self.arms = {s: _Arm(body, self.fk, s) for s in SIDES}
        self.delta = {s: np.zeros((T, 3)) for s in SIDES}
        self.swiv = {s: np.zeros(T) for s in SIDES}

    def _sd(self, P, normal=False, idx=None):
        fr = self.frames if idx is None else [(b, p[idx], m[idx]) for b, p, m in self.frames]
        return self.body.body_sd(None, P, normal=normal, frames=fr)

    # ---------------------------------------------------------------- passes (each only adds to the corrections)
    def hand_body(self, s):
        a = self.arms[s]
        _, W = a.solve(self.delta[s], self.swiv[s])
        sd, _, n = self._sd(W[:, None] + a.H, normal=True)
        need = a.r_hand[None] - sd
        pos = np.maximum(need - TOL, 0)
        if not pos.any():
            return
        d = _unit((n * pos[..., None]).sum(1))
        k = need.argmax(1)
        cosk = np.maximum(np.einsum("ij,ij->i", d, n[np.arange(self.T), k]), 0.35)
        self.delta[s] += d * np.where(pos.max(1) > 0, need.max(1) / cosk, 0)[:, None]

    def arm_body(self, s):
        a = self.arms[s]
        E, W = a.solve(self.delta[s], self.swiv[s])
        sd, _ = self._sd(a.arm_pts(E, W))
        need = (a.r_arm[None] - sd).max(1)
        idx = np.flatnonzero(need > TOL)
        if not len(idx):
            return
        cur, d0 = self.swiv[s][idx], self.delta[s][idx]
        # the wrist may also move a little away from the body (horizontal outward normal at the wrist): a hand 4 cm further out
        # is far less visible than an elbow swung out to the side (arms akimbo)
        _, _, nw = self._sd(W[idx][:, None], normal=True, idx=idx)
        out = nw[:, 0] * np.array([1.0, 0.0, 1.0])
        out = _unit(np.where(np.linalg.norm(out, axis=1, keepdims=True) < 1e-6, [0.0, 0.0, -1.0], out))
        cands = [(np.clip(cur + c, -SWIVEL_MAX, SWIVEL_MAX), p)
                 for c in np.arange(-SWIVEL_MAX, SWIVEL_MAX + 1e-9, SWIVEL_STEP) for p in PUSH]
        pts = []
        for sw, p in cands:                                   # all candidates in one distance query
            Ec, Wc = a.solve(d0 + out * p, sw, idx)
            pts.append(a.arm_pts(Ec, Wc, idx))
        n_a = pts[0].shape[1]
        sdc, _ = self._sd(np.concatenate(pts, 1), idx=idx)
        pen = np.stack([(a.r_arm[None] - sdc[:, k * n_a:(k + 1) * n_a]).max(1) for k in range(len(cands))], 1)   # [n, C]
        SW = np.stack([c[0] for c in cands], 1)
        PP = np.array([c[1] for c in cands])[None]
        cost = np.maximum(pen, 0) + np.abs(SW - cur[:, None]) / SWIVEL_STEP * SWIVEL_COST + PP * PUSH_COST
        k = cost.argmin(1)
        r = np.arange(len(idx))
        take = cost[r, k] < np.maximum(need[idx], 0) - 1e-9
        best_s = np.where(take, SW[r, k], cur)
        best_n = np.where(take, pen[r, k], need[idx])
        self.swiv[s][idx] = best_s
        self.delta[s][idx] = d0 + out * np.where(take, PP[0, k], 0)[:, None]
        still = best_n > TOL
        if still.any():                                     # nothing frees it: push the wrist out along the arm's normal
            j = idx[still]
            E, W = a.solve(self.delta[s][j], self.swiv[s][j], j)
            sd, _, n = self._sd(a.arm_pts(E, W, j), normal=True, idx=j)
            w = np.maximum(a.r_arm[None] - sd, 0)[..., None]
            self.delta[s][j] += _unit((n * w).sum(1)) * best_n[still][:, None]

    def hands(self):
        for s, o in (("left", "right"), ("right", "left")):
            a, b = self.arms[s], self.arms[o]
            _, Wa = a.solve(self.delta[s], self.swiv[s])
            Eb, Wb = b.solve(self.delta[o], self.swiv[o])
            close = np.flatnonzero(np.linalg.norm(Wa - Wb, axis=1) < 0.35)          # hands that can touch at all
            if len(close):
                rr = None
                for _ in range(HAND_ITERS):                    # interlocking fingers: the deepest point alone flips direction,
                    _, Wa = a.solve(self.delta[s], self.swiv[s])   # so push along the depth-weighted mean normal and repeat
                    _, Wb = b.solve(self.delta[o], self.swiv[o])
                    A, Bc, r = _capsules(b, Wb[close], self.body, idx=close)
                    rr = r + self.body.radius[f"{s}Finger"]
                    dep, n = _capsule_pen_all((Wa[:, None] + a.H[:, 1:])[close], A, Bc, rr)
                    pos = np.maximum(dep - TOL, 0)
                    if not pos.any():
                        break
                    d = _unit((n * pos[..., None]).sum(1))
                    k = dep.argmax(1)
                    cosk = np.maximum(np.einsum("ij,ij->i", d, n[np.arange(len(close)), k]), 0.35)
                    m = (np.where(pos.max(1) > 0, dep.max(1) / cosk, 0) * 1.05)[:, None]
                    self.delta[s][close] += 0.5 * d * m
                    self.delta[o][close] -= 0.5 * d * m
            # a hand inside the other forearm: the hand moves out (the arm is the bigger, slower part)
            Pf = Wa[:, None] + a.H
            ab = (Wb - Eb)[:, None]
            u = np.clip(((Pf - Eb[:, None]) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.1, 0.85)
            v = Pf - (Eb[:, None] + ab * u[..., None])
            dep = ARM_R * self.body.radius[f"{o}LowerArm"] + a.r_hand[None] - np.linalg.norm(v, axis=-1)
            k = dep.argmax(1)
            dm = dep[np.arange(self.T), k]
            self.delta[s] += _unit(v[np.arange(self.T), k]) * np.where(dm > TOL, dm, 0)[:, None]

    def run(self):
        def sweep():
            for s in SIDES:
                self.hand_body(s)
                self.arm_body(s)
            self.hands()
        for _ in range(ITERS):
            sweep()
        for s in SIDES:                                     # continuous in time, then fill what smoothing gave back
            self.delta[s] = _continuous(self.delta[s], RATE_M)
            self.swiv[s] = _continuous(self.swiv[s], np.deg2rad(RATE_DEG))
        sweep()
        for s in SIDES:
            self.delta[s] = _continuous(self.delta[s], RATE_M)
            self.swiv[s] = _continuous(self.swiv[s], np.deg2rad(RATE_DEG))
        return self

    # ---------------------------------------------------------------- write the arm rotations
    def result(self, q0):
        q, fk, rig, T = self.q, self.fk, self.rig, self.T
        out = q.copy()
        changed = np.zeros(T, bool)
        for s in SIDES:
            a = self.arms[s]
            m = (np.linalg.norm(self.delta[s], axis=1) > 1e-4) | (np.abs(self.swiv[s]) > 1e-4)
            if not m.any():
                continue
            changed |= m
            E, W = a.solve(self.delta[s], self.swiv[s])
            Wu, Wl, Wh = fk[f"{s}UpperArm"][1], fk[f"{s}LowerArm"][1], fk[f"{s}Hand"][1]
            Wpar = fk[rig.parent[f"{s}UpperArm"]][1]
            # each segment = its original world rotation swung onto the new direction: the forearm keeps its own twist in the
            # world (no twist is passed down from a swivelled upper arm), so the wrist's local rotation changes only by the swing
            Wu_new = _swing(_unit(a.E - a.S), _unit(E - a.S)) * Wu
            Wl_new = _swing(_unit(a.W - a.E), _unit(W - E)) * Wl
            for b, rot in ((f"{s}UpperArm", Wpar.inv() * Wu_new), (f"{s}LowerArm", Wu_new.inv() * Wl_new),
                           (f"{s}Hand", Wl_new.inv() * Wh)):
                out[m, BONE_INDEX[b]] = rot.as_quat()[m]
        for b in range(out.shape[1]):                       # quaternion sign continuity (the browser slerps frame to frame)
            flip = np.einsum("ij,ij->i", out[1:, b], out[:-1, b]) < 0
            if flip.any():
                out[:, b] *= np.cumprod(np.where(np.concatenate([[False], flip]), -1.0, 1.0))[:, None]
        out = out.astype(np.float32)
        out[~changed] = q0[~changed]
        return out, changed


MAX_STEP = 30.0           # ° per frame (25 fps) for an arm / wrist bone — anything faster is a pop (tests/test_motion.py: < 35°)
ARM_BONES = [BONE_INDEX[f"{s}{b}"] for s in SIDES for b in ("UpperArm", "LowerArm", "Hand")]


def limit_steps(q, bones=ARM_BONES, max_deg=MAX_STEP):
    """safety net: arm / wrist bones that rotate faster than max_deg in one frame are rate-limited (retarget.clamp_velocity,
    forward + backward so nothing lags); bones that never exceed it are returned unchanged. Some recordings carry a fast palm
    flip that retiming for connected signing makes faster still."""
    from .retarget import clamp_velocity
    ang = np.degrees(2 * np.arccos(np.clip(np.abs((q[1:, bones] * q[:-1, bones]).sum(-1)), 0, 1)))
    fast = [b for b, a in zip(bones, ang.max(0) if len(ang) else []) if a > max_deg]
    if not fast:
        return q, 0
    out = clamp_velocity(np.array(q, np.float64), fast, max_deg=max_deg - 2.0)
    return out.astype(np.float32), len(fast)


def resolve(q, body: Body, report=False):
    """q [T, len(BONES), 4] (the body's own local rotations, already fitted) → repaired q (float32) [, report]."""
    q0 = np.asarray(q, np.float32)
    if len(q0) == 0:
        return (q0, dict(frames_changed=0)) if report else q0
    sv = Solver(q0, body).run()
    out, changed = sv.result(q0)
    out, n_fast = limit_steps(out)
    if not report:
        return out
    return out, dict(frames_changed=int(changed.sum()), rate_limited_bones=n_fast,
                     max_shift_cm=round(100 * max(float(np.linalg.norm(sv.delta[s], axis=1).max()) for s in SIDES), 1),
                     max_swivel_deg=round(float(np.degrees(max(np.abs(sv.swiv[s]).max() for s in SIDES))), 1))
