"""Hand recovery layer for the production extractor (modules/mediapipe_pose.Holistic) — "method C" of lab4-handExtractor.ipynb.

Holistic stays the main source of pose / face / hands. When it loses a hand while the wrist is raised, a MediaPipe Hand Landmarker (the same
21-point model, IMAGE mode) is run on a ZOOMED, forearm-aligned crop around where the hand must be — the previous hand box (+ velocity) first,
then the pose wrist. A candidate is accepted only if it sits on the pose wrist (no background hands, no left/right swap). A failed recovery
is not retried for 2 frames, then less and less often (a hand that is not there costs almost nothing). Optionally the hands are smoothed with a One-Euro filter.

Why: Holistic finds a hand with a pose-guided ROI only; when the pose is off (fast motion, small / far hand, webcam) the hand is lost. Measured on
the 14 iPhone clips (lab4): missing-hand frames 3.5 % → 1.3 % (clean), 4.0 % → 1.8 % (browser drops 2 of 3 frames), PCK@0.1 +1.6 pts.

THAISLM_HAND_RECOVERY=0 turns it off (the extractor then behaves exactly as before); THAISLM_HAND_SMOOTH=1 turns the One-Euro filter on.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import cv2
import numpy as np

HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
SIDE = {"L": dict(wrist=15, elbow=13, pinky=17, index=19, thumb=21), "R": dict(wrist=16, elbow=14, pinky=18, index=20, thumb=22)}
HIP = {"L": 23, "R": 24}


def enabled():
    return os.environ.get("THAISLM_HAND_RECOVERY", "1").strip().lower() not in ("0", "false", "off", "no")


def reacquire():
    """v11 arm X2: full-frame Hand Landmarker re-acquisition while the pose-guided ROI has lost a RAISED hand (adaptive Lab4 method D)"""
    return os.environ.get("THAISLM_HAND_REACQUIRE", "0").strip().lower() in ("1", "true", "on", "yes")


def detector_path():
    """v11 arm X1: a pose-independent hand detector (YOLO, artifacts/runs/v11-hand-detector) — research / server opt-in (Ultralytics AGPL)"""
    if os.environ.get("THAISLM_HAND_DETECTOR", "0").strip().lower() not in ("1", "true", "on", "yes"):
        return None
    p = Path(os.environ.get("THAISLM_HAND_DETECTOR_WEIGHTS", Path(__file__).resolve().parents[1] / "artifacts" / "runs" / "v11-hand-detector" / "weights" / "best.pt"))
    return p if p.exists() else None


def smoothing():
    return os.environ.get("THAISLM_HAND_SMOOTH", "0").strip().lower() in ("1", "true", "on", "yes")


def hand_model_path(near=None):
    """env MP_HAND_MODEL → hand_landmarker.task next to the Holistic model → the MediaPipe cache (downloaded once if missing)"""
    if os.environ.get("MP_HAND_MODEL"):
        return Path(os.environ["MP_HAND_MODEL"])
    if near is not None and (Path(near).parent / "hand_landmarker.task").exists():
        return Path(near).parent / "hand_landmarker.task"
    p = Path.home() / ".cache" / "mediapipe_tasks" / "hand_landmarker.task"
    if not p.exists():
        import urllib.request
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HAND_MODEL_URL, p)
    return p


# ------------------------------------------------------------------------------------------------------------ geometry (pixels)
def _px(lm, hw):
    H, W = hw
    return lm[..., :2] * np.array([W, H], np.float32)


def _size(p):
    return float(np.max(p.max(0) - p.min(0)))


def _pose_roi(pose, side, hw):
    """centre px, square side px of where the pose model thinks this hand is (None if the wrist is not seen)"""
    H, W = hw
    ix = SIDE[side]
    if pose[ix["wrist"], 3] < 0.3:
        return None
    P = pose[:, :2] * np.array([W, H], np.float32)
    w, e = P[ix["wrist"]], P[ix["elbow"]]
    tip_ix = [ix["pinky"], ix["index"], ix["thumb"]]
    tips = P[tip_ix].mean(0)
    c = 0.5 * (w + tips) if pose[tip_ix, 3].mean() > 0.3 else w
    fore = np.linalg.norm(w - e) if pose[ix["elbow"], 3] > 0.3 else 0.0
    sh = np.linalg.norm(P[11] - P[12]) if pose[11, 3] > 0.3 and pose[12, 3] > 0.3 else 0.0
    s = max(1.15 * fore, 0.55 * sh, 3.2 * np.linalg.norm(tips - w), 48.0)
    return c, float(min(s, 0.9 * max(H, W)))


def _forearm_angle(pose, side, hw):
    ix = SIDE[side]
    if pose[ix["wrist"], 3] < 0.3 or pose[ix["elbow"], 3] < 0.3:
        return 0.0
    H, W = hw
    d = (pose[ix["wrist"], :2] - pose[ix["elbow"], :2]) * np.array([W, H], np.float32)
    return float(math.degrees(math.atan2(d[0], -d[1])))


def _raised(pose, side, margin=0.05):
    hip = pose[HIP[side]]
    return bool(hip[3] < 0.3 or pose[SIDE[side]["wrist"], 1] < hip[1] + margin)


def _plausible(lm, pose, side, hw, tol=1.4):
    """the hand must sit on the pose wrist (≤ tol × forearm); False when the wrist is not seen (cannot be checked: the caller decides)"""
    H, W = hw
    ix = SIDE[side]
    if pose[ix["wrist"], 3] < 0.3:
        return False
    p = _px(lm, hw)
    w = pose[ix["wrist"], :2] * np.array([W, H], np.float32)
    fore = np.linalg.norm((pose[ix["wrist"], :2] - pose[ix["elbow"], :2]) * np.array([W, H], np.float32)) if pose[ix["elbow"], 3] > 0.3 else 0.15 * max(H, W)
    return bool(np.linalg.norm(p[0] - w) <= tol * max(fore, 30.0))


def _crop(rgb, c, s, out, ang):
    a = math.radians(ang)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32) * (s / out)
    t = np.asarray(c, np.float32) - R @ np.array([out / 2, out / 2], np.float32)
    M = np.concatenate([R, t[:, None]], 1)
    crop = cv2.warpAffine(rgb, M, (out, out), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    return crop, M


def _back(lm, M, out, hw):
    H, W = hw
    q = (lm[:, :2] * out) @ M[:, :2].T + M[:, 2]
    res = np.empty_like(lm)
    res[:, 0], res[:, 1] = q[:, 0] / W, q[:, 1] / H
    res[:, 2] = lm[:, 2] * out * float(np.linalg.norm(M[:, 0])) / W
    return res


class OneEuro:
    """One-Euro filter (Casiez 2012): low cut-off when the point is still, high when it moves fast"""

    def __init__(self, min_cutoff=1.0, beta=8.0, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _a(cut, dt):
        r = 2 * math.pi * cut * dt
        return r / (r + 1)

    def __call__(self, x, t):
        if self.x is None or t - self.t > 0.5:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.dx = self.dx + self._a(self.dc, dt) * ((x - self.x) / dt - self.dx)
        self.x = self.x + self._a(self.mc + self.beta * np.abs(self.dx), dt) * (x - self.x)
        self.t = t
        return self.x.copy()


class _HandSmoother:
    """One-Euro on pixel coordinates divided by a SLOW average of the hand size (a per-frame size would inject its own jitter)"""

    def __init__(self):
        self.f, self.size = OneEuro(), None

    def reset(self):
        self.f.x, self.size = None, None

    def __call__(self, hand, t, hw):
        H, W = hw
        sc = np.array([W, H, W], np.float32)
        sz = max(_size(hand[:, :2] * sc[:2]), 1.0)
        self.size = sz if self.size is None else 0.9 * self.size + 0.1 * sz
        return self.f(hand * sc / self.size, t) * self.size / sc


# ------------------------------------------------------------------------------------------------------------ the layer
class HandRecovery:
    """apply(rgb, pose, lh, rh, t_ms) → (lh, rh) with the hands Holistic lost recovered (and optionally smoothed). One instance per video."""

    def __init__(self, model_path=None, smooth=None, out=256, near=None):
        from mediapipe.tasks.python import BaseOptions, vision
        self.net = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path or hand_model_path(near))), running_mode=vision.RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4, min_tracking_confidence=0.4))
        self.out = out
        self.smooth = smoothing() if smooth is None else smooth
        self.prev = {"L": None, "R": None}                    # (landmarks, frame index) of the last accepted hand
        self.vel = {"L": np.zeros(2, np.float32), "R": np.zeros(2, np.float32)}
        self.cool = {"L": 0, "R": 0}
        self.fails = {"L": 0, "R": 0}
        self.filt = {"L": _HandSmoother(), "R": _HandSmoother()}
        self.i = 0
        self.stats = {"holistic": 0, "recovered": 0, "frames": 0, "reacquired": 0, "detector": 0}
        self.reacq = reacquire()
        dp = detector_path()
        self.det = None
        if dp is not None:
            from ultralytics import YOLO
            self.det = YOLO(str(dp))
        self._full = (-1, [])                                  # (frame index, full-frame candidates) — computed at most once per frame

    def close(self):
        self.net.close()

    def _detect(self, crop):
        import mediapipe as mp
        r = self.net.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
        return [(np.array([(p.x, p.y, p.z) for p in lm], np.float32), float(hd[0].score)) for lm, hd in zip(r.hand_landmarks, r.handedness)]

    def _size_ok(self, lm, pose, side, hw):
        """a recovered hand must have a believable size: within 0.5–2× the last hand of this side, and 0.33–1.5× the forearm (Holistic's own hands
        measured on 2,959 frames: 1st–96th percentile of hand size / forearm; a speck on the face or a lone finger is not a hand)"""
        H, W = hw
        size = _size(_px(lm, hw))
        pv = self.prev[side]
        if pv is not None and self.i - pv[1] <= 12:
            exp = _size(_px(pv[0], hw))
            if exp > 0 and not 0.5 * exp <= size <= 2.0 * exp:
                return False
        ix = SIDE[side]
        if pose[ix["wrist"], 3] >= 0.3 and pose[ix["elbow"], 3] >= 0.3:
            fore = float(np.linalg.norm((pose[ix["wrist"], :2] - pose[ix["elbow"], :2]) * np.array([W, H], np.float32)))
            if fore > 0 and not 0.33 * fore <= size <= 1.5 * fore:
                return False
        return True

    def _recover(self, rgb, pose, side, other):
        hw = rgb.shape[:2]
        if self.cool[side] > 0:
            self.cool[side] -= 1
            return None
        rois = []
        pv = self.prev[side]
        if pv is not None and self.i - pv[1] <= 12:                                    # 1) where the hand just was (+ velocity)
            p = _px(pv[0], hw)
            rois.append(((p.max(0) + p.min(0)) / 2 + self.vel[side] * (self.i - pv[1]), max(_size(p) * 2.2, 40.0), 0.0))
        pr = _pose_roi(pose, side, hw)
        if pr is not None and _raised(pose, side):                                      # 2) the pose wrist (a hanging hand is not worth the compute)
            rois.append((pr[0], pr[1], _forearm_angle(pose, side, hw)))
            if self.fails[side] % 3 == 2:
                rois.append((pr[0], pr[1] * 1.5, 0.0))
        for c, s, ang in rois:
            crop, M = _crop(rgb, c, s, self.out, ang)
            cont = pv is not None and self.i - pv[1] <= 2                                  # the hand was there a moment ago → a continuation
            for lm, score in self._detect(crop):
                if score < (0.6 if cont else 0.75):                                        # a hand that re-appears from nowhere must be convincing:
                    continue                                                               # on the wrist and sure of itself (lone frames flipped borderline words)
                lm = _back(lm, M, self.out, hw)
                if not _plausible(lm, pose, side, hw, 1.4 if cont else 0.7) and not (cont and pose[SIDE[side]["wrist"], 3] < 0.3):
                    continue                                                               # (only a continuation may be accepted without the body to check it)
                if not self._size_ok(lm, pose, side, hw):
                    continue
                if other is not None and np.linalg.norm(_px(lm, hw)[0] - _px(other, hw)[0]) < 0.25 * _size(_px(other, hw)):
                    continue                                                           # that is the other hand
                self.fails[side] = 0
                return lm
        # v11 X1 / X2: candidates that do not depend on the pose ROI, tried only for a RAISED hand (or one whose wrist the pose lost)
        if (self.reacq or self.det is not None) and (pr is None or _raised(pose, side)):
            for lm, score, src in self._full_frame(rgb):
                if score < 0.6:
                    continue
                if not _plausible(lm, pose, side, hw, 0.9) and not (pv is not None and self.i - pv[1] <= 2 and pose[SIDE[side]["wrist"], 3] < 0.3):
                    continue
                if not self._size_ok(lm, pose, side, hw):
                    continue
                if other is not None and np.linalg.norm(_px(lm, hw)[0] - _px(other, hw)[0]) < 0.25 * _size(_px(other, hw)):
                    continue
                self.fails[side] = 0
                self.stats["detector" if src == "det" else "reacquired"] += 1
                return lm
        self.fails[side] += 1
        self.cool[side] = 0 if not rois else 2 if self.fails[side] < 3 else min(2 * self.fails[side], 10)   # a hand that is really absent is tried less and less often
        return None

    def _full_frame(self, rgb):
        """hands found without the pose: X1 = detector boxes → zoomed crops → landmarks; X2 = the Hand Landmarker on the whole frame"""
        if self._full[0] == self.i:
            return self._full[1]
        hw = rgb.shape[:2]
        out = []
        if self.det is not None:
            r = self.det.predict(rgb, imgsz=640, conf=0.35, verbose=False)[0]
            for (x0, y0, x1, y1) in r.boxes.xyxy.cpu().numpy():
                c = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32); sz = 1.6 * max(x1 - x0, y1 - y0, 24.0)
                crop, M = _crop(rgb, c, sz, self.out, 0.0)
                for lm, score in self._detect(crop):
                    out.append((_back(lm, M, self.out, hw), score, "det"))
        if self.reacq:
            for lm, score in self._detect(rgb):
                lm = lm.copy()                                  # already in full-frame normalised coordinates
                out.append((lm, score, "full"))
        self._full = (self.i, out)
        return out

    def apply(self, rgb, pose, lh, rh, t_ms=0.0):
        hw = rgb.shape[:2]
        res = {"L": lh, "R": rh}
        for s in "LR":
            if res[s].any():
                self.stats["holistic"] += 1
                continue
            other = res["R" if s == "L" else "L"]
            lm = self._recover(rgb, pose, s, other if other.any() else None)
            if lm is not None:
                res[s] = lm
                self.stats["recovered"] += 1
        for s in "LR":
            if not res[s].any():
                self.filt[s].reset()
                continue
            if self.prev[s] is not None:
                d = _px(res[s], hw)[0] - _px(self.prev[s][0], hw)[0]
                self.vel[s] = 0.6 * self.vel[s] + 0.4 * d / max(self.i - self.prev[s][1], 1)
            self.prev[s] = (res[s].copy(), self.i)                                       # the RAW hand is what the next ROI follows
            if self.smooth:
                res[s] = self.filt[s](res[s], t_ms / 1000.0, hw).astype(np.float32)
        self.i += 1
        self.stats["frames"] += 1
        return res["L"], res["R"]


# ---------------------------------------------------------------------------------------------------------------------------- full-frame fill
def fill_enabled():
    return os.environ.get("THAISLM_HAND_FILL", "1").strip().lower() not in ("0", "false", "off", "no")


def same_hand(a, b, hw):
    """two 21-point hands are the same hand when their points coincide on average (< 0.25 of the hand size). Wrists alone are not enough:
    palms pressed together have their wrists side by side."""
    pa, pb = _px(a, hw), _px(b, hw)
    return float(np.mean(np.linalg.norm(pa - pb, axis=1))) < 0.25 * max(_size(pb), 1.0)


def assign_fill(pose, hands, cands, hw, k=1.0):
    """hands {"L", "R"} (zeros = missing) + full-frame Hand Landmarker candidates → hands with the missing sides filled.
    A candidate fills side s when (1) it is not the hand Holistic already has on the other side (same_hand), (2) its wrist is within k shoulder
    widths of side s's pose wrist, and (3) it is nearer to that wrist than to the other side's — unless the other side is already taken by Holistic
    (then the remaining hand can only be this one). No shoulders in the pose → nothing is filled (no body to check a hand against)."""
    H, W = hw
    if pose[11, 3] <= 0 or pose[12, 3] <= 0:
        return hands, 0
    sw = float(np.linalg.norm((pose[11, :2] - pose[12, :2]) * np.array([W, H], np.float32)))
    if sw <= 0:
        return hands, 0
    used, n = set(), 0
    for s in "LR":
        if hands[s].any():
            continue
        o = "R" if s == "L" else "L"
        best, bd = None, 1e9
        for j, c in enumerate(cands):
            if j in used or (hands[o].any() and same_hand(c, hands[o], hw)):
                continue
            wd = float(np.linalg.norm(_px(c, hw)[0] - pose[SIDE[s]["wrist"], :2] * np.array([W, H], np.float32))) / sw
            od = float(np.linalg.norm(_px(c, hw)[0] - pose[SIDE[o]["wrist"], :2] * np.array([W, H], np.float32))) / sw
            if wd < bd and (wd <= od or hands[o].any()):
                best, bd = j, wd
        if best is not None and bd <= k:
            hands = dict(hands); hands[s] = cands[best].astype(np.float32); used.add(best); n += 1
    return hands, n


class HandFill:
    """Phase 4 (extractor fix): a full-frame Hand Landmarker (its own palm detector, VIDEO-mode tracking) fills a hand Holistic did not return.
    Holistic finds hands only through a pose-guided ROI, so a hand raised beside / in front of the face with the forearm out of the frame, fists at
    the face, or palms pressed together are often missed (user's webcam clip, labelled per second: hand recall 0.80 → 0.88, both-of-two-visible
    0.54 → 0.71, one-visible 0.86 → 0.92, false hands with no hand visible 0.03 → 0.03). Runs only on frames with a missing side.
    THAISLM_HAND_FILL=0 = off. Same rules as webapp/web/public/workers/holistic.worker.js (fillHands)."""

    def __init__(self, near=None, conf=0.4):
        from mediapipe.tasks.python import BaseOptions, vision
        self.net = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_model_path(near))), running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=conf, min_hand_presence_confidence=conf, min_tracking_confidence=conf))
        self.last_t, self.filled = -1, 0
        self.last = (False, False)                                                 # (left, right) filled on the last frame

    def close(self):
        self.net.close()

    def apply(self, rgb, pose, lh, rh, t_ms):
        self.last = (False, False)
        if lh.any() and rh.any():
            return lh, rh
        import mediapipe as mp
        t = max(int(t_ms), self.last_t + 1); self.last_t = t                       # VIDEO mode needs increasing timestamps
        r = self.net.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), t)
        cands = [np.array([(p.x, p.y, p.z) for p in h], np.float32) for h in r.hand_landmarks]
        hands, n = assign_fill(pose, {"L": lh, "R": rh}, cands, rgb.shape[:2])
        self.filled += n
        self.last = (not lh.any() and hands["L"].any(), not rh.any() and hands["R"].any())
        return hands["L"], hands["R"]


def keep_fill(filled, has, t, max_gap_s):
    """filled [T] bool (a hand of this side came from the fill), has [T] bool (the side has a hand, filled or not), t [T] seconds →
    filled frames to KEEP. A fill inside a gap of Holistic's own hand that is bounded by real hands on both sides and no longer than max_gap_s
    is dropped: the standard schema interpolates such a gap (modules/schema.fill_hand_gaps), exactly as before the fill existed. Only longer
    gaps and gaps at the start / end of the utterance (no interpolation there) keep the filled hand."""
    filled, has = np.asarray(filled, bool), np.asarray(has, bool)
    real = has & ~filled
    keep = filled.copy()
    T, i = len(real), 0
    while i < T:
        if real[i]:
            i += 1; continue
        j = i
        while j < T and not real[j]:
            j += 1
        if i > 0 and j < T and (t[j] - t[i - 1]) <= max_gap_s + 1e-6:              # bounded and short: the interpolation covers it
            keep[i:j] = False
        i = j
    return keep
