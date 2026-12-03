# Student Model (experimental)

The NR network takes about 100 ms per 1920 px frame, so Smooth Motion shows a
residual that is several game frames old and carried along the motion. The
Student Model is a small network distilled from NR (the "teacher") that runs on
**every** captured frame at native resolution in a few milliseconds.

It is HDRNet-style: a guide network looks at a 480 px copy of the capture and
predicts a bilateral grid of local affine colour transforms (about 32 px cells
at 1080p, 8 brightness bins); the grid is sliced per pixel and applied to the
native RGB. Two variants:

- **plain**: input = the capture. Output = local affine transform of the capture.
- **refiner**: input = the capture and the Smooth Motion residual
  (Smooth Motion frame − capture). Output = local affine transform of the
  capture + a per-cell, per-channel weight on that residual. It starts as plain
  Smooth Motion and learns where to keep, scale or drop the carried residual.
  This is how the teacher acts as an on-device correction: NR keeps running at
  its own cadence, and its (stale) result is an input the student checks against
  the current frame.

Nothing here works without honest data: raw captures of the game (not overlay
output) and the teacher run on them. A student trained on other footage does
not transfer (see "Pilot status").

## Setup

```sh
python3 -m venv ~/.venvs/dlss-student
~/.venvs/dlss-student/bin/pip install -r scripts/student/requirements.txt
```

PyTorch with the MPS backend (Apple GPU) is used when available. Data, caches
and weights stay outside the repository (`*.safetensors` and `*.pt` are ignored).

## Steps

1. **Record raw frames.** In the app, use "Record Raw Frames" while playing
   (Smooth Motion settings as you normally play). Each session is written to
   `~/Library/Application Support/DLSS 5 - Apple Silicon/RawCaptures/<session>/`
   (`frames/%06d.png`, `frames.csv`, `session.json`). Record several sessions,
   ideally in different areas of the game; a few minutes each is plenty to start.

2. **Run the teacher offline** on every frame (about 0.35 s per 1080p frame on
   an M5 Pro, so roughly 10 minutes per minute of 30 FPS footage):

   ```sh
   APP="dist/DLSS_5_APPLE_SILICON.app/Contents/MacOS/DLSS_5_APPLE_SILICON"
   RAW="$HOME/Library/Application Support/DLSS 5 - Apple Silicon/RawCaptures"
   "$APP" --export-teacher --sequence "$RAW/<session>" --output ~/student-data/<session> \
          --width 1920 --smooth-latency 3 --tone 0.7 --structure 0.7
   ```

   `--width` is the teacher's processing size (use 1920: the student should
   learn the best result, not the one the live cadence allows). Match `--tone`,
   `--structure`, `--intensity` and `--profile` to the settings you play with;
   the student learns exactly one setting. `--smooth-latency N` also writes what
   Smooth Motion shows when each result lands N frames late (3 is about 1920 px
   at 30 FPS); the refiner needs it. `--matrix-units` uses the faster kernels
   (rounding differences only). A plain PNG folder works as `--sequence` too.
   The tool reads the stored 8-bit values without colour management, as the
   live app sees them.

3. **Train** with sessions held out strictly (different session, ideally a
   different area of the game):

   ```sh
   cd scripts/student
   ~/.venvs/dlss-student/bin/python train.py --variant refiner \
       --train ~/student-data/s1 ~/student-data/s2 --test ~/student-data/s3 \
       --steps 6000 --out ~/student-data/refiner.safetensors --crops ~/student-data/crops
   ~/.venvs/dlss-student/bin/python train.py --variant plain ... --out ~/student-data/plain.safetensors
   ```

   The first run per export builds `cache/` next to it (about 6.2 MB per 1080p
   frame per stream; raw, teacher and smooth). Held-out metrics are printed at
   initialisation (= Smooth Motion for the refiner, = raw for plain) and every
   `--eval-every` steps. `evaluate.py WEIGHTS SESSION...` re-evaluates a file.

   Deploy a variant only if, on held-out sessions, it beats Smooth Motion on
   `full` and `edges` without a worse `temporal` (flicker) number, and the crops
   look right (HUD text, faces, foliage in motion).

4. **Check it in the app** (quality against the teacher on every frame, the
   student pass alone, and Smooth Motion with and without it):

   ```sh
   "$APP" --student-test --sequence "$RAW/<held-out session>" --student ~/student-data/refiner.safetensors \
          --latency-frames 3 --tone 0.7 --structure 0.7
   ```

5. **Install** and enable:

   ```sh
   mkdir -p "$HOME/Library/Application Support/DLSS 5 - Apple Silicon/Student"
   cp ~/student-data/refiner.safetensors "$HOME/Library/Application Support/DLSS 5 - Apple Silicon/Student/student.safetensors"
   ```

   The **Student Model** switch appears under Smooth Motion once that file
   exists (it is off by default). A new file is picked up on the next frame; an
   unreadable file stops processing with an error that names it.

## Files

- `model.py`: the model and the weights file format (mirrored by
  `Sources/NeuralScreenMac/StudentModel.swift`; change both together).
- `data.py`: export folders, caches, session ranges (`DIR:START:END`).
- `train.py`: training with L1 + low/high-frequency + temporal terms.
- `evaluate.py`: held-out metrics and comparison crops.
- `parity.py APP RAW.png [SMOOTH.png] --variant plain|refiner`: checks that the
  app's Metal kernels reproduce PyTorch (expect MAE < 0.0001, max 1/255).

## Weights format

safetensors, float32 (float16 also accepted). Metadata: `format` =
`dlss5-student-bgrid`, `version` = `1`, `variant` (`plain` | `refiner`),
`bins`, `lowres_long_edge`, `input_channels`, `residual_scale`, plus
`description`, `teacher`, `train_sessions`, `test_sessions`, `held_out` for
provenance. Tensors (PyTorch layouts): `c1..c3`, `l1`, `l2`, `g1`, `g2`
(3×3 convolutions), `fc1`, `fc2` (linear), `head` (1×1, `bins × coefficients`
outputs ordered coefficient-major), and the guide `guide.ccm` [3,3],
`guide.ccm_bias` [3], `guide.slopes` [3,16], `guide.mix` [3], `guide.mix_bias` [1].

## Pilot status

The only frames available when this was built were not raw captures: `runner`
was cut from a macOS screen recording made while the overlay was running (its
pixels are already overlay output, rescaled and video-compressed), and
`fast`/`pan`/`static`/`cut` are synthetic pans over one screenshot. The pilot
on them is a pipeline smoke test, not evidence of quality on the game:

- Trained on the synthetic clips, tested on `runner` (unseen scene): plain
  0.0118 and refiner 0.0064 MAE against the teacher, versus Smooth Motion 0.0062
  and raw 0.0122. Trained on `runner`, tested on the synthetic clips: plain
  0.114 (far worse than raw 0.0105) and refiner 0.0103 (Smooth Motion 0.0028).
  Neither variant transfers across scenes from this little data.
- Same clip, later frames held out (not a strict split): refiner 0.0051, plain
  0.0062, Smooth Motion 0.0065; moving edges 0.0196 / 0.0225 / 0.0244.
- The student pass costs about 1–3 ms of GPU time per 1080p frame on an M5 Pro
  (1.0 ms when the GPU was otherwise quiet; guide network about 0.9 ms,
  slice/apply about 0.15 ms).
