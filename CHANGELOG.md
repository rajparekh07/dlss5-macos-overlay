# Changelog

## Unreleased

- Smooth Motion: optional Realtime presentation at the capture rate, carrying the latest neural frame along the scene motion between network refreshes.
- Smooth Motion skips captures that repeat the previous picture, searches motion candidates at the flow working size instead of per output pixel, and hands its tracked motion to the network.
- Matrix Units: the window blocks run on Metal 4 tensor operations on GPUs with matrix units (M5 and later); a setting restores the reference kernels, which video export always uses.
- The branched feed-forward projects with one block-diagonal GEMM (bit-identical, faster).
- Matrix Units: cheaper E4M3 rounding, a fused attention block for the 64- and 128-channel blocks, a smaller 32-channel block kernel, fused downsample/upsample transitions and a one-kernel split-block feed-forward; same network output as before, about 30% less time per pass at 1920 px.
- Settings saved by earlier builds keep their values when new options are added.
- Reuse the optical-flow session across capture gaps; pack padded 1080p network inputs in one GPU pass.
- Diagnostics: `--source-size`, `--step`, `--reference-kernels` and `--smooth-test` (with `--capture-size`, `--duplicates`, `--kernel-compare`, `--fade`).
- Realtime processing runs off the main thread; the overlay and preview draw straight into Metal layers, the overlay moves only when the window does, and the controls update a few times per second.
- Telemetry Log (off by default): a CSV row per capture with capture-to-screen latency, stage times, network start/land and residual age; the header shows p50/p95 latency and residual age.
- Record Raw Frames (off by default): lossless PNGs of every new captured picture with `frames.csv` and `session.json`, for training.
- Capture Size: Native or Match Content (capped at 1280/1920/2560 px); the overlay scales up with a Catmull-Rom filter.
- Processing Size adds 1024, 1472 and 1600 px.
- Smooth Motion: Tone Glide (on by default) eases the broad tone of a new neural frame in over two captures, repeated captures included. An Ambiguity Guard and a CPU DIS motion estimator are available to the diagnostics only; neither measured better than the default.
- Student Model (off; shown only when weights are installed): a small Metal bilateral-grid model, about 1 ms per 1080p frame, distilled from NR. `--export-teacher`, `--student-test`, `--student-apply` and `scripts/student/` record, train and check it.
- Fullscreen Output (⌥⌘F): the overlay fills the screen the source window is on, aspect kept with black bars, above the menu bar and Dock; the source keeps keyboard and controller focus.
- Record Raw Frames encodes PNGs about 1.7x faster on up to six threads and is cleared on Stop.
- System audio is captured only while recording with audio; capture runs as a latency-critical activity.
- Diagnostics: `--smooth-test` reports low/high-pass error, moving-edge error, the landing step and error by residual age, and adds `--variants`, `--dump-masks`, `--flow-eval`.

## 0.2.2

- Explicitly request Screen Recording permission from Refresh; report unrelated capture errors separately.

- Prefer stable development signing for local builds to avoid stale Screen Recording grants after rebuilds.
- Document recovery when macOS shows permission enabled but screen capture is denied.

## 0.2.1

- Renamed workspaces to Realtime and Upload Video.
- Embedded NR.dlss into local app builds and load it automatically in both modes.
- Removed manual model selection and dependence on a saved model path.
- Added source publication documentation, public-tree checks and model-free CI.

## 0.2.0

- Offline video processing with progress, cancellation and Original/Result playback.
- Preserve video timestamps and frame count; export H.264 with optional AAC audio.
- Handle portrait orientation and protect source files and existing exports.


## 0.1.0

- Native macOS screen/window capture with MLX and Metal neural processing.
- Click-through overlay toggle, global shortcuts, preview, PNG and video recording.
