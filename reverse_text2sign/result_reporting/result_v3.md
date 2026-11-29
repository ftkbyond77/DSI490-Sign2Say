# ThaiSLM Reverse — Result Report v3: hands that stay out of the body, fingers that do not vanish

**Scope (owner's request, 2026-11-26):** the reverse avatar is fine as a PoC / demo but hands and fingers look wrong: a hand or
fingers disappear unnaturally, the other hand sinks into the body (through the jacket), hands pass through things they touch.
First a deep error analysis, then fixes, then before/after measurement and a real test, repeated until good. **Reverse part only**
(`reverse_text2sign/`); the forward part and the rest of the project were not touched. $0 cloud.

---

## 0. TL;DR

| question | answer |
|---|---|
| What was wrong? | Five measured defects, none visible in the v2 2D fidelity numbers (they are 3D, body-specific): **(A)** the signer's passive arm, retargeted onto the avatar's wider body and bulky jacket, put the elbow inside the torso and the hand inside the hip — only a fingertip stuck out (the reported picture, "ชอบ"); **(B)** signs made *at* the chest went up to 8 cm *into* it; **(C)** an untracked hand was shown as the avatar's T-pose hand (dead-straight fingers, thumb out); **(D)** landmark noise bent knuckles sideways / backwards past anatomy, so neighbouring fingers crossed and "disappeared"; **(E)** retimed palm flips made the arm jump up to 108° in one frame. |
| What changed? | Three layers, all at request time (no library rebuild): **`hands.py`** per clip (relaxed handshape for untracked hands, the avatar's own rest arm while the passive arm hangs low and still, knuckles kept in anatomical range — letters keep their handshape); **`collide.py`** per sentence on the **chosen character's own mesh** (`body.py`: torso / head proxies from the skinned VRM): hands and forearms pushed out of the body to its surface, hands out of each other, by the least visible change (wrist offset, elbow swivel, small wrist push), eased in time; an arm-pop safety net. |
| Did it work? | 169 Thai sentences (everyday set + frozen held-out set), same metric before / after: **hand inside the torso 61 % → 0.6 % of sentences, forearm inside the torso 96 % → 0 %, T-pose hand 92 % → 0 %, impossible knuckles 91 % → 5 %, crossed fingers 72 % → 9 %**, worst arm jump 108° → 30° per frame. The remaining finger flags are fingerspelled names (letters are deliberately not limited). Library (9,734 clips): clips with any defect **96 % → 5 %** (§4.1). All 5 characters (VRM 0 + 1): torso penetration → ~0. |
| Real test | Docker `reverse-api` rebuilt and running; the product page (`:8080/text`, the screen of the report) plays the repaired motion (`collision_fixed_frames` in the IR); "ชอบ" in the real browser: signing hand in front of the chest, the other arm hangs naturally. `pytest`: **64 passed** (19 new v3 tests), `compileall` + `pyflakes` clean on every changed file. |
| Cost | Motion step 22 → 121 ms per sentence (p50, CPU; p95 220 ms), $0 cloud. |

---

## 1. How the problem was measured

The avatar is a skinned mesh; "a hand inside the body" is a 3D statement about that mesh, so the measurement is built from it
(`t2s/motion/body.py`):

* the skinned VRM mesh is read at rest; every vertex belongs to the humanoid bone that moves it most (hair excluded — hands may
  pass in front of hanging hair; clothing skinned to the torso is part of the torso);
* **rigid regions** — torso (hips, spine, chest, upper chest, shoulders, upper legs) and head (neck, head): in each bone's frame
  the vertices are cut into 1.5 cm slices, each slice → a convex polygon (24-direction support function). Signed distance of a
  point = max over the sides → negative inside. The proxy follows the bone (torso lean, head turn);
* **capsules**: upper arm / forearm (radius = the mesh's 75th-percentile distance from the bone, sleeves included), palm and the
  15 finger segments per hand.

Metric (`t2s/eval/contacts.py`, per frame): `torso_hand` a hand point > 1 cm inside the torso; `torso_arm` an arm point (elbow
end of the upper arm, forearm) inside the torso by more than half the sleeve radius; `head_hand`; `hand_hand` a finger point of
one hand inside the other hand; `hand_arm` inside the other forearm; `finger_hyper` a knuckle bent backwards > 35° or sideways >
30°; `finger_cross` neighbouring finger centre lines closer than one finger radius; `hand_dead` all 15 finger joints at identity
(the T-pose hand); `finger_palm` / `thumb_palm` a fingertip / thumb tip inside its own palm.

**Baseline = the v2 code itself** (git `HEAD` 70f27b5 in a separate worktree, same models, same metric files) — not a
re-implementation. Data: all **9,734 library clips** (stroke frames, as `/api/sign` plays them) and **169 Thai sentences**
(`tests/conversation.tsv` + the frozen `tests/language_heldout.tsv`, phrasebook off = generated from signs).

## 2. Deep error analysis (v2)

### 2.1 Numbers

| defect | library: % frames | library: % clips (> 5 % frames) | sentences: % frames | sentences: % sentences | depth p95 |
|---|---|---|---|---|---|
| forearm / elbow inside the torso (`torso_arm`) | 38.1 | 66.3 | 44.9 | **96.4** | 6–8 cm |
| hand inside the torso (`torso_hand`) | 5.8 | 19.0 | 6.0 | **61.0** | **8.2–8.5 cm** |
| hand inside the head | 0.02 | 0.07 | 0 | 0 | — |
| hand through the other hand (`hand_hand`) | 3.2 | 15.4 | 0.9 | 25.4 | 1.6 cm |
| hand through the other forearm | 1.3 | 5.7 | 0.3 | 6.5 | 1.3–2.9 cm |
| T-pose hand — untracked (`hand_dead`) | 17.9 | 21.5 | **36.0** | **91.7** | — |
| knuckle past anatomy (`finger_hyper`) | 35.3 | 76.3 | 21.3 | 90.5 | — |
| neighbouring fingers through each other (`finger_cross`) | 15.8 | 53.0 | 8.7 | 72.2 | — |
| fingertip / thumb inside its own palm | 0.00 | 0.01 | 0 | 0 | — |
| arm / wrist jump > 35° in one frame | 5 clips | | p95 40.7°, max **108°** | | |

Every one of the 169 sentences had at least one of these.

### 2.2 Root causes

**A. The passive arm (the reported "ชอบ" picture).** The library avatar's dominant hand is always the right one (left-dominant
signers are mirrored at build time). The left arm of most clips is the signer's *resting* arm — hanging at the side or resting
at the belly, often with the elbow pulled back. v1/v2 retarget it like any arm: wrist placed relative to the shoulder × shoulder
width, elbow from the signer's elbow. On the VRoid body (narrow shoulders, wide puffy jacket) that lands the elbow inside the
side / back of the torso and the hand inside the hip — e.g. "ฉัน": left elbow 12 cm from the midline at z = +0.14 (behind the
torso's front), wrist at x = −0.19 where the jacket hem is ±0.18 wide. On screen: the arm vanishes into the jacket and a
fingertip sticks out (image §5). v2 had a chest guard, but only for the **wrist target**, only for |x| < 12 cm and y 1.12–1.45 m —
not the fingers, not the forearm, not the hips or the jacket.

**B. Contact signs at the chest.** MediaPipe pose depth is relative; retargeting scales it per clip for bone rigidity, and the
avatar's torso is deeper than the signer's. A hand that touches the chest in the video sits 5–8 cm inside it ("ชอบ": 8.2 cm,
forearm 9.9 cm). v2 fixed the same bias at the face (`face_depth_shift`) but not at the body.

**C. Untracked hands.** When MediaPipe loses a hand for longer than the cleaner can bridge, `retarget.fill_and_smooth` holds the
last pose, then eases every joint to the identity rotation. For a VRM that is the T-pose hand: fingers straight and spread
flat, thumb sticking out forward. 18 % of all library frames, almost always the passive hand.

**D. Knuckle noise.** Curled / occluded fingers have unreliable landmarks; the retargeter limits the PIP / DIP hinges but lets
the knuckle (MCP) swing up to 100° in any direction. Measured lateral lean: 95th percentile 27–42° (natural: 15–25° straight,
near 0° curled), backwards up to 48° (natural ≈ 20–30°). The whole hand also leans ≈ 10° towards the little finger on average.
Neighbouring fingers, which on the VRoid hand nearly touch at rest (1.9 cm apart, 1.8 cm thick), then pass through each other
— the hand looks like it has fewer fingers.

**E. Pops.** Some recordings carry a fast palm flip (tracking); retiming for connected signing makes it faster still — up to
108° per frame in a sentence.

What it is **not**: fingers curling into their own palm (0 %), the thumb through the palm (0 %), hands inside the head (≈ 0 —
the v2 face-depth fix holds).

## 3. Design of the fix

```mermaid
flowchart LR
  L[library clip<br/>q.bin, unchanged] --> H["hands.py (per clip, cached)<br/>• untracked hand → relaxed handshape<br/>• passive arm low + still → rest arm<br/>• knuckles: flexion −25…100°, lean ±18–25° (×¼ when curled), no crossing<br/>(letters: handshape kept)"]
  H --> C[compose.py<br/>strokes + transitions]
  C --> F[fit.py<br/>chosen character]
  F --> X["collide.py on THAT character's mesh (body.py)<br/>• hand points → surface of torso / head<br/>• arm → elbow swivel ± small wrist push (least visible)<br/>• hand ↔ hand / forearm separated<br/>• ramped + smoothed in time, IK in the elbow plane<br/>• safety net: arm ≤ 30°/frame"]
  X --> W[browser]
```

Choices and why:

* **At request time, not in the library.** Transitions are synthesised per sentence (a hand can sweep through the body between
  two clean signs) and every character has its own body — a library-level fix cannot see either. No rebuild (the 45-min
  library build and the memory-mapped files stay as they are); the repair is deterministic and cached per clip.
* **Contact is kept, penetration is not.** Hand points are pushed to the body *surface* (finger radius), so "ฉัน" still touches
  the chest; only the part that went inside moves. The hand translates rigidly — its world orientation and the handshape are
  kept; the forearm keeps its own twist.
* **Least visible change.** For an arm inside the body the solver searches the elbow swivel (±50°) together with a 0–6 cm wrist
  move away from the body, cost-weighted (a 10° swivel ≈ a 4 cm wrist move ≈ 6 mm of remaining penetration). An earlier
  version with swivel only fixed every penetration but produced arms-akimbo poses; the passive-arm rest rule plus the wrist push
  removed them (images in §5).
* **Smooth in time.** Corrections are raised to a ramped envelope (≤ 1.2 cm / 5° per frame) and lightly smoothed, then a final
  pass fills what smoothing gave back. Frames that need nothing are returned bit-identical.
* **Passive arm = the avatar's own rest arm** while the non-dominant wrist is below the belly (< 1.05 m, fully; > 1.12 m not at
  all), nearly still (< 0.35 m/s) and > 25 cm from the other hand (two-handed contact is never touched). It is collision-free on
  this body and is the same arm every sentence starts and ends with.
* **Knuckle limits, not a handshape model.** Only the anatomically impossible part is cut; the thumb is left as recorded. Number
  handshapes change by ≤ 10° median (หนึ่ง–เก้า), wide-spread **letters** (เอ, แอ, อู hold ~50° in every frame — a real
  handshape) are excluded from the limits.

## 4. Results

### 4.1 Before / after — same metric, same data

**169 Thai sentences** (composed, default avatar):

| defect | v2 % frames | v3 % frames | v2 % sentences | v3 % sentences |
|---|---|---|---|---|
| forearm / elbow inside the torso | 44.9 | **0** | 96.4 | **0** |
| hand inside the torso | 6.0 | **0.0** | 61.0 | **0.6** (1 sentence, 1 frame, 1.0 cm) |
| hand inside the head | 0 | 0 | 0 | 0 |
| hand through the other hand | 0.88 | 0.17 | 25.4 | 8.9 (depth p95 1.4 cm: fingers of two-handed signs touching) |
| hand through the other forearm | 0.25 | 0.08 | 6.5 | 5.3 |
| T-pose hand | 36.0 | **0** | 91.7 | **0** |
| knuckle past anatomy | 21.3 | 0.48 | 90.5 | 4.7 (fingerspelled words — letters not limited) |
| fingers through each other | 8.7 | 0.84 | 72.2 | 8.9 (fingerspelled names: สมชาย, มานี, ปิติ, สมศรี …) |
| sentences with any flag | | | **100** | **20.7** |
| arm jump per frame (p95 / max) | 40.7° / 108° | 29.2° / 29.8° | | |

**All 9,734 library clips** (stroke frames as played; v3 = `hands.natural` + `collide.resolve`):

| defect | v2 % frames | v3 % frames | v2 % clips (> 5 % frames) | v3 % clips |
|---|---|---|---|---|
| forearm / elbow inside the torso | 38.12 | **0.01** | 66.3 | **0.1** |
| hand inside the torso | 5.81 | **0.01** | 19.0 | **0.0** |
| hand inside the head | 0.02 | 0.00 | 0.1 | 0.0 |
| hand through the other hand | 3.20 | 0.54 | 15.4 | 3.4 |
| hand through the other forearm | 1.27 | 0.28 | 5.7 | 1.8 |
| T-pose hand | 17.93 | **0** | 21.5 | **0** |
| knuckle past anatomy | 35.30 | **0** | 76.3 | **0** |
| fingers through each other | 15.80 | 0.15 | 53.0 | 0.7 (letters) |
| clips with any flag (> 5 % frames) | | | **96.2** | **5.3** |
| arm / wrist jump > 35° in one frame | | | 5 clips | 0 clips |

What remains is almost only **two hands in contact** (พบ / เจอ, กอด, จีน, name signs …): fingers of one hand ≤ 1.7 cm into the
other's proxy in 0.5 % of frames — a first version of the hand ↔ hand step pushed along the single deepest point, which flips
direction when fingers interlock (พบ stayed at 47 % of frames); pushing along the depth-weighted mean normal, repeated four times,
brought those clips to 0–16 %.

**Every character** (5 sentences, each character's own mesh; v3 motion fitted to the body, then repaired):

| character | VRM | forearm in torso v2 → v3 (% frames) | hand in torso v2 → v3 |
|---|---|---|---|
| Default (library avatar) | 0 | 24.8 → 0 | 3.0 → 0 |
| Model 1 | 0 | 96.7 → 0.1 | 6.7 → 0 |
| Model 2 | 0 | 31.6 → 0 | 4.3 → 0 |
| gojo | 1 | 1.0 → 0 | 2.4 → 0 |
| yuta | 1 | 8.0 → 0 | 3.6 → 0 |

(v2 column here already includes the per-clip hand repair; the full v2 numbers are the tables above.)

### 4.2 Latency

Engine.run per sentence (60 everyday sentences, median of 3 runs, laptop CPU, idle machine):

| | p50 | p95 | max |
|---|---|---|---|
| v2 | 22 ms | 35 ms | 42 ms |
| v3 | 121 ms | 220 ms | 275 ms |

Docker (2 CPU threads, through the gateway): 0.15–0.35 s per sentence on the library avatar, gojo, yuta; 0.28–0.45 s on the two
bulky models (more frames to repair). Every character's proxies are built in the background character scan at start-up, so the
first sentence on a character does not pay the ≈ 0.5 s mesh read. One solver sweep fewer (2 instead of 3) was measured: same
flags, 20 % faster — kept.

### 4.3 Tests

`python main.py test` → **64 passed** (45 v2 + 19 new): no hand / forearm in the torso or head and hands barely touching on six
sentences incl. "ชอบ"; the same sentences *with the repair off* do penetrate (the test is not vacuous); contact-free motion is
returned bit-identical; no T-pose hand, no impossible knuckle, < 15 % crossed-finger frames on บ้าน / มาก (v2: 100 %); letters keep
their handshape; the resting arm of "ชอบ" is the rest arm; every character in `vrm/` builds its proxies and stays out of its own
body. `test_strokes_are_not_changed` now compares against the hand-repaired clip with the collision repair off (strokes are
still untouched by transitions). `compileall` and `pyflakes` are clean on every changed file.

## 5. What it looks like

Front view and two side views, the same moments (top v2, bottom v3) — rendered by the real web front end (three-vrm).

**"ชอบ"** (the reported case): v2 — the left hand inside the jacket at the hip, the signing hand's forearm in the chest; v3 —
the passive arm hangs, the signing hand is in front of the chest.
![ชอบ views](image_v3/cmp_chop_views.jpg)
![ชอบ hands](image_v3/cmp_chop_hands.jpg)

**"ฉัน"** — the passive hand inside the jacket (only a fingertip visible) → arm at rest; the index still touches the chest.
![ฉัน](image_v3/cmp_chan_views.jpg)

**"สวัสดี"** — passive forearm inside the side of the torso → at rest. **"บ้าน"** — untracked passive hand (T-pose fingers) →
relaxed hand.
![สวัสดี](image_v3/cmp_sawasdee_views.jpg)
![บ้าน](image_v3/cmp_baan_hands.jpg)

Knuckle limits on handshapes (raw v2 vs repaired, the same frames): "เข้าใจ" and "ดี" keep their handshapes; the passive hand of
"ดี" goes from the T-pose hand to the rest hand.
![fingers](image_v3/fingers_raw_vs_repaired.jpg)

## 6. Real test

* `docker compose build reverse-api && docker compose up -d --no-deps reverse-api` (only the reverse back end restarted; healthy).
* Product page `http://localhost:8080/text` (Next.js front end → gateway `/t2s` → reverse-api): "ฉันชอบกินไข่" → glosses
  ไข่ ฉัน กิน ชอบ; the IR reports `collision_fixed_frames: 87`, `t_collide_ms` ≈ 0.2 s on the container (2 CPU threads). Seeking
  to "ชอบ" at 0.5×: the signing hand is in front of the chest, fingers visible; the other arm hangs at the side — the defect of
  the report screenshot is gone.

## 7. Limits — what is still not perfect

* **Proxies, not the exact mesh.** Each body slice is a convex polygon: the concave armpit is treated as filled (upper-arm
  samples start at the elbow end for that reason); clothing that flares beyond the slice hull is approximate. Hair is ignored.
* **Two-handed contact** keeps a residual ≤ 1.7 cm in 0.2–0.5 % of frames (fingers of the two hands touching in some signs: พบ,
  กอด, จีน); a hand near the other forearm in 0.1–0.3 %.
* **Fingerspelling letters are not knuckle-limited** (a real spread cannot be told from noise on one letter); their crossed /
  spread frames are the remaining finger flags.
* **The metric is mine.** Torso / hand / arm thresholds were chosen on this avatar (and checked visually); the knuckle limits
  come from anatomy and are partly what the `finger_hyper` metric checks — the visual comparisons in §5 are the independent
  evidence. A Deaf reviewer's eye on the review pack is still the real test for sign correctness.
* The resting-arm rule uses height + stillness; a two-handed sign made very low and still with the hands > 25 cm apart would be
  read as resting (none found in the renders checked).

## 8. Files

| file | change |
|---|---|
| `t2s/motion/body.py` | new — collision proxies from each VRM's skinned mesh |
| `t2s/motion/collide.py` | new — the per-sentence collision solver + arm-pop safety net |
| `t2s/motion/hands.py` | new — untracked-hand relax, resting arm, knuckle limits (cached per clip) |
| `t2s/eval/contacts.py` | new — the metrics of §1 (library / sentence scans) |
| `t2s/motion/compose.py` | clips read through `hands.natural_clip` |
| `t2s/avatar.py` | each character's collision proxies built in the background character scan |
| `t2s/pipeline.py` | `render(collide=True)`: repair after fitting, on the character's own body; IR `collision_fixed_frames`, `t_collide_ms` |
| `t2s/motion/rig.py` | `Rig.path`; FK computes only the requested bones' chains (same result, faster) |
| `tests/test_motion.py` | 19 new tests (§4.3) |
| `README.md` | pipeline table row |
