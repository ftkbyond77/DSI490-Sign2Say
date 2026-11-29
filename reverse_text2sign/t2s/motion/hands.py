"""Natural hands (v3): untracked hands get a relaxed handshape, a resting arm rests, finger knuckles stay inside anatomy.

Error analysis (result_v3.md §2), all 9,734 library clips, stroke frames, v2:
  * 18 % of frames (22 % of clips; 36 % of the frames of composed sentences) show an UNTRACKED hand: MediaPipe lost it, the
    retargeter held the last pose and then eased to the identity rotation = the avatar's T-pose hand — fingers dead straight,
    thumb sticking out sideways. Nobody's resting hand looks like that; it reads as a broken / missing hand.
  * the passive (non-dominant) arm of the signer hangs at the side or rests at the belly; retargeted onto a body with other
    proportions and a bulky jacket its elbow lands inside the torso and the hand inside the hip (only a fingertip sticks out of
    the jacket — the reported "missing hand"). While it is low, still and away from the other hand it is not part of the sign,
    so it takes the avatar's own rest arm (rest_passive).
  * finger knuckles (MCP) bent sideways > 30° or backwards > 35° in 35 % of frames (up to 50°); neighbouring fingers through
    each other in 16 %. Real knuckles abduct ≈ 15–25° with the finger straight and almost not at all when it is curled
    (collateral ligaments), and hyper-extend ≈ 20–30°. Past that, fingers cross and the hand looks like it has fewer fingers. The
    cause is landmark noise of curled / occluded fingers, not the signing.
All three are repaired per library clip when it is read (compose.py, cached), before transitions are built; strokes are otherwise
unchanged. The thumb is left as recorded (its range is large and handshape-defining), and so are the finger knuckles of
fingerspelling letters: some letters (เอ, แอ, อู) hold a wide spread in every frame of the recording — a handshape, not noise
(letters only get the untracked-hand repair). The limits are generous (spread V / 5 handshapes stay intact); only the
anatomically impossible range is cut.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation as R

from .rig import BONE_INDEX, FINGERS, SEGS, SIDES

DEAD_DEG = 2.0            # all 15 finger joints this close to identity = the untracked fill, not a recorded handshape
RAMP = 4                  # frames to blend into / out of the relaxed handshape
# MCP limits (deg): flexion range, abduction with the finger straight (it shrinks to 25 % when fully curled)
FLEX = (-25.0, 100.0)
ABD = {"Index": 22.0, "Middle": 18.0, "Ring": 18.0, "Little": 25.0}


@lru_cache(maxsize=1)
def _relaxed():
    from .compose import rest_pose
    return rest_pose().astype(np.float64)


def _slerp(a, b, w):
    """per-row slerp of quaternions a → b by weight w [n]."""
    ra, rb = R.from_quat(a), R.from_quat(b)
    return (ra * R.from_rotvec((ra.inv() * rb).as_rotvec() * w[:, None])).as_quat()


def dead_frames(q, side):
    idx = [BONE_INDEX[f"{side}{f}{g}"] for f in FINGERS for g in SEGS]
    ang = np.degrees(2 * np.arccos(np.clip(np.abs(np.asarray(q[:, idx, 3], np.float64)), 0, 1)))
    return (ang < DEAD_DEG).all(1)


def relax_untracked(q):
    """untracked-hand frames → the relaxed handshape of the rest pose (fingers + thumb), eased in / out over RAMP frames."""
    q = np.array(q, np.float64)
    rest = _relaxed()
    for side in SIDES:
        dead = dead_frames(q, side)
        if not dead.any():
            continue
        w = dead.astype(float)
        for r in range(1, RAMP + 1):                                 # cosine ramp around every dead run
            k = 0.5 + 0.5 * np.cos(np.pi * r / (RAMP + 1))
            w[:-r] = np.maximum(w[:-r], dead[r:] * k)
            w[r:] = np.maximum(w[r:], dead[:-r] * k)
        m = w > 0
        for f in FINGERS:
            for g in SEGS:
                b = BONE_INDEX[f"{side}{f}{g}"]
                q[m, b] = _slerp(q[m, b], np.repeat(rest[b][None], m.sum(), 0), w[m])
    return q.astype(np.float32)


ORDER = ("Index", "Middle", "Ring", "Little")
CROSS_DEG = 4.0           # a finger may lean towards its neighbour at most this much more than the neighbour leans back
#                           (VRoid fingers nearly touch at rest: 1.9 cm apart, 1.8 cm thick — more convergence overlaps them)


def _axes(side, rig):
    """per finger: rest direction r0, palm normal pn (palms down at rest), lateral axis l (towards the little finger, both
    hands — VRoid hands are mirror images in x, so +Z is the little-finger side of either hand)."""
    pn = np.array([0, -1.0, 0])
    out = {}
    for f in ORDER:
        r0 = rig.rest[f"{side}{f}Intermediate"] - rig.rest[f"{side}{f}Proximal"]
        r0 = r0 / np.linalg.norm(r0)
        l = np.cross(pn, r0)
        l = l / np.linalg.norm(l) * np.sign(np.cross(pn, r0)[2] or 1.0)
        out[f] = (r0, pn, l)
    return out


def limit_fingers(q, rig=None):
    """every non-thumb MCP (proximal bone): flexion in FLEX; sideways lean within ±ABD (shrinking to 25 % as the finger curls —
    the collateral ligaments tighten); and no finger leans past its neighbour by more than CROSS_DEG (crossed fingers). Only the
    direction of the bone changes; its axial twist is kept."""
    from .rig import get_rig
    rig = rig or get_rig()
    q = np.array(q, np.float64)
    for side in SIDES:
        ax = _axes(side, rig)
        rot, d, flex, lat = {}, {}, {}, {}
        for f in ORDER:
            r0, pn, l = ax[f]
            rot[f] = R.from_quat(q[:, BONE_INDEX[f"{side}{f}Proximal"]])
            d[f] = rot[f].apply(r0)
            flex[f] = np.degrees(np.arctan2(d[f] @ pn, d[f] @ r0))
            lat[f] = np.degrees(np.arcsin(np.clip(d[f] @ l, -1, 1)))
        f2 = {f: np.clip(flex[f], *FLEX) for f in ORDER}
        lat2 = {}
        for f in ORDER:
            lim = ABD[f] * (1 - 0.75 * np.clip(f2[f] / 90.0, 0, 1))
            lat2[f] = np.clip(lat[f], -lim, lim)
        for _ in range(3):                                   # neighbours do not cross: lat(index side) ≤ lat(little side) + CROSS
            for a, b in zip(ORDER[:-1], ORDER[1:]):
                ex = np.maximum(lat2[a] - lat2[b] - CROSS_DEG, 0)
                lat2[a] = lat2[a] - ex / 2
                lat2[b] = lat2[b] + ex / 2
        for f in ORDER:
            bad = (np.abs(f2[f] - flex[f]) > 0.25) | (np.abs(lat2[f] - lat[f]) > 0.25)
            if not bad.any():
                continue
            r0, pn, l = ax[f]
            fr, ar = np.radians(f2[f][bad]), np.radians(lat2[f][bad])
            d2 = np.cos(ar)[:, None] * (np.cos(fr)[:, None] * r0 + np.sin(fr)[:, None] * pn) + np.sin(ar)[:, None] * l
            swing_old = _min_rot(r0, d[f][bad])
            twist = swing_old.inv() * rot[f][bad]
            qq = (_min_rot(r0, d2) * twist).as_quat()
            b_ = BONE_INDEX[f"{side}{f}Proximal"]
            qq[(qq * q[bad, b_]).sum(1) < 0] *= -1
            q[bad, b_] = qq
    return q.astype(np.float32)


def _min_rot(a, b):
    """shortest rotations taking the unit vector a to the unit rows b."""
    c = np.cross(a, b)
    s = np.linalg.norm(c, axis=1)
    ang = np.arctan2(s, b @ a)
    return R.from_rotvec(c / np.maximum(s, 1e-12)[:, None] * ang[:, None])


REST_Y = (1.05, 1.12)     # m (library avatar): a non-dominant wrist below 1.05 (belly / hip) rests fully, above 1.12 not at all
REST_SPEED = (0.35, 0.6)  # m/s: … and only while it is (nearly) still (fully below 0.35, not above 0.6)
REST_APART = 0.25         # m: never while it is near the other hand (two-handed contact low in front of the body)
REST_RAMP = 6             # frames


def rest_passive(q, dominant, rig=None):
    """the NON-dominant arm, while it hangs low and still (it is not part of the sign), → the avatar's own rest arm.
    The signer's resting arm retargets badly onto a body with other proportions (elbow pulled back into the torso, hand inside
    the jacket at the hip, result_v3.md §2.2); the rest arm is the one every sentence starts and ends with, so it is natural,
    collision-free on this body and consistent between signs."""
    from .compose import rest_pose, wrists
    q = np.array(q, np.float64)
    T = len(q)
    if T < 3:
        return q.astype(np.float32)
    side = "left" if dominant == "right" else "right"
    W = wrists(q.astype(np.float32), rig)
    k = 0 if side == "left" else 1
    y = W[:, k, 1]
    sp = np.r_[0, np.linalg.norm(np.diff(W[:, k], axis=0), axis=1)] * 25.0
    sp = np.convolve(sp, np.ones(5) / 5, "same")
    apart = np.linalg.norm(W[:, 0] - W[:, 1], axis=1) > REST_APART
    w = (np.clip((REST_Y[1] - y) / (REST_Y[1] - REST_Y[0]), 0, 1) *
         np.clip((REST_SPEED[1] - sp) / (REST_SPEED[1] - REST_SPEED[0]), 0, 1) * apart)
    if w.max() < 0.05:
        return q.astype(np.float32)
    env = w.copy()                                                     # ease in / out (cosine) around resting runs
    for r in range(1, REST_RAMP + 1):
        kk = 0.5 + 0.5 * np.cos(np.pi * r / (REST_RAMP + 1))
        env[:-r] = np.maximum(env[:-r], w[r:] * kk)
        env[r:] = np.maximum(env[r:], w[:-r] * kk)
    from scipy.ndimage import gaussian_filter1d
    env = np.clip(gaussian_filter1d(env, 1.5, mode="nearest"), 0, 1)
    m = env > 1e-3
    rest = rest_pose().astype(np.float64)
    bones = [f"{side}{b}" for b in ("UpperArm", "LowerArm", "Hand")] + [f"{side}{f}{g}" for f in FINGERS for g in SEGS]
    for bn in bones:
        b = BONE_INDEX[bn]
        q[m, b] = _slerp(q[m, b], np.repeat(rest[b][None], m.sum(), 0), env[m])
    return q.astype(np.float32)


def natural(q, letter=False, dominant=None):
    """the per-clip hand repair used by the composer (letter: a fingerspelling clip — knuckle limits not applied; dominant:
    the clip's dominant hand, its other arm rests while it hangs low and still)."""
    q = relax_untracked(q)
    if dominant in SIDES and not letter:
        q = rest_passive(q, dominant)
    return q if letter else limit_fingers(q)


_CACHE: dict = {}
_CACHE_MAX = 2048          # clips (≈ 60 kB each)


def natural_clip(lib, key, q, letter=False):
    """natural() of a library clip, cached per (library, clip): clips are immutable, the repair is deterministic. The avatar's
    dominant hand is always the right one (left-dominant signers are mirrored when the library is built)."""
    k = (id(lib), key, letter)
    hit = _CACHE.get(k)
    if hit is not None and len(hit) == len(q):
        return hit
    out = natural(q, letter=letter, dominant="right")
    out.setflags(write=False)                              # shared between requests: never modified in place
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[k] = out
    return out
