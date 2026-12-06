# DLSS 5 — Apple Silicon

Experimental neural image enhancement for Apple Silicon Macs, inspired by
[NeuralScreen](https://github.com/perseval-BLR/DLSS5-NeuralScreen).
A native Swift app with **Realtime** screen processing and **Upload Video** export,
powered by MLX and Metal. This is an independent project, not an official NVIDIA
or Apple product. 

![DLSS 5 neural rendering of a YouTube video at approximately 6 processing FPS](docs/assets/promo.jpg)

Realtime NR.dlss processing of a YouTube video playing in Chrome: **~6 FPS**, using the **Cinematic** profile.

## What this fork adds

This fork of [gtrg55/dlss5-macos-overlay](https://github.com/gtrg55/dlss5-macos-overlay)
targets smooth, low-smear Realtime play at high Processing Sizes, especially
for 30 FPS games captured at 60 FPS (for example over PS Remote Play).
How it was done, including what didn't work, is written up in
[Making a neural renderer keep up with a 30 FPS game on a MacBook](https://raj.parekhs.co/blog/neural-rendering-30fps-apple-silicon/).

- **Smooth Motion.** Realtime can show every captured frame instead of waiting
  for the network. Between network refreshes, the last neural result is carried
  along the scene motion using VideoToolbox optical flow. At motion edges, each
  pixel picks the best-matching motion vector from its neighbours, and where no
  vector matches, only the tone of the result is kept. This removes the ghosting
  around moving objects.
- **Matrix Units.** On M5-class GPUs, the network's window blocks (attention and
  feed-forward) run on Metal 4 tensor operations. The network runs about 40%
  faster, and the output differs from the reference kernels only by rounding.
  You can turn it off in the footer. Video export always uses the reference kernels.
- **Fused matrix kernels.** A fused attention block for the 64- and 128-channel
  blocks, a 32-channel block that uses half the threadgroup memory, fused
  downsample/upsample transitions, a one-kernel split-block feed-forward and
  cheaper E4M3 rounding take about another third off each network pass. The
  output is bit-identical to the earlier matrix kernels.
- **Tone Glide** (on by default). Most of what the network changes is broad
  tone, so a fresh result used to land as a visible step. The new result's tone
  now eases in over two captures, starting from what is on screen. This more
  than halves the landing step for a few percent of mean error.
- **Realtime off the main thread.** Realtime processing no longer runs on the
  main thread. The overlay and preview draw straight into Metal layers, the
  overlay moves only when the source window does, and the controls refresh a
  few times per second instead of every frame.
- **Less wasted GPU work.** Repeated captures, such as every second frame of a
  30 FPS game captured at 60 FPS, skip motion estimation entirely. Motion
  candidates are searched once at 960×540 instead of at every output pixel.
  The network reuses Smooth Motion's motion estimate. Padded 1080p inputs are
  packed in one GPU pass.
- **Capture and processing sizes.** Capture Size can be Native, or Match
  Content capped at 1280, 1920 or 2560 px. Processing Size adds 1024, 1472 and
  1600 px.
- **Fullscreen Output** (⌥⌘F). The processed image fills the source window's
  screen; the game keeps keyboard and controller focus.
- **Settings carry over.** Settings saved by earlier builds keep their values
  when new options are added.
- **Stable local signing.** `scripts/sign-app.sh` uses an installed local or
  development certificate, so Screen Recording permission survives rebuilds.
- **New diagnostics.**
  - `--smooth-test` replays a recorded frame sequence through Smooth Motion
    without screen capture. It reports timing, moving-edge error, the landing
    step and error by residual age.
  - `--reference-kernels`, `--source-size` and `--step` extend the existing
    benchmarks.
  - **Telemetry Log** (off by default) writes a CSV row per capture with
    capture-to-screen latency and stage times.
  - **Record Raw Frames** (off by default) saves lossless captures for analysis
    and training.
- **Student Model** (experimental, off and hidden unless weights are installed).
  A small Metal bilateral-grid model distilled from NR runs in about 1 ms per
  1080p frame. It does not yet beat Smooth Motion. `scripts/student/` records,
  trains and checks it.

Measured on an M5 Pro by replaying a recorded 1080p gameplay clip with the
overlay closed. Network time is per pass; error is the mean absolute
difference from a full-rate reference, where lower means less smear:

| Processing Size | Network time (upstream → fork) | Network refreshes/s (fork) | Smooth Motion error (upstream → fork) |
| --- | --- | --- | --- |
| 1920 px | 166 → 102 ms | 9.7 | 0.0089 → 0.0088 |
| 1280 px | 85 → 51 ms | 18.0 | 0.0087 → 0.0085 |

The table predates the fused matrix kernels. In a separate, uncontended
benchmark, those kernels cut the bare network from 94.2 to 63.3 ms at 1920 px
(−33%, faster in 40 of 40 paired frames) and from 59.6 to 41.8 ms at 1472 px.
At 1472 px under Smooth Motion, network refreshes rose from 15 to 20 per
second and the median residual age fell from 117 to 83 ms.

Live capture shares the GPU with the captured app and with screen capture
itself, so live rates are lower. For 30 FPS games, start with Smooth Motion on,
60 FPS capture and 1600 px. Move to 1920 px if the header's network rate stays
near 10/s.

## Two workspaces

| Realtime | Upload Video |
| --- | --- |
| Capture a display or game window | Open a local SDR video |
| Click-through overlay with an on/off switch | Process every frame and export MP4/H.264 |
| Before/after comparison and PNG snapshots | Preserve original size and frame timing |
| Record MP4 with optional system audio | Optional source audio exported as stereo AAC |
| Global overlay and stop shortcuts | Progress, cancellation and Original/Result playback |

Both workspaces use **NR.dlss** automatically. The finished local app includes
the model; there is no model selector. The interface is English only.

![Upload Video workspace](docs/assets/upload-video.png)

## Build from source

**This repository contains source code, not the prepared application or model
weights.** Prepare the model once before packaging the app.

Requirements: Apple Silicon, macOS 26+, full Xcode with Swift 6.2+ and the Metal
Toolchain, CMake, Ninja, and Python 3.10+ for model preparation.

From the project directory:

```sh
# Supply your own nvngx_dlssnr.dll as the extraction input.
./scripts/prepare-model.sh /path/to/nvngx_dlssnr.dll

# Packages NR.dlss into the local application.
./scripts/build-app.sh
./Launch.command
```

The result is `dist/DLSS_5_APPLE_SILICON.app`. It includes `NR.dlss` and can run
independently of the project folder without Python or Xcode. Local builds use an installed development certificate when available,
with an ad-hoc fallback; they are not notarized public releases.

[Build instructions](docs/BUILDING.md) · [Game setup](docs/TESTING_GAME.md) ·
[Video processing](docs/PROCESS_VIDEO.md)

## Quick start

For a game, select **Realtime**, wait for **NR.dlss · Ready**, refresh the sources
and choose the game window. Allow Screen Recording when macOS requests it.
Start with **Natural**, **512 px** and **30 FPS**, click **Start**, then enable
**Overlay On / Off**. Windowed or borderless mode is preferred for initial testing.

- **⌥⌘1** — show or hide the overlay.
- **⌥⌘F** — Fullscreen Output: fill the screen with the processed image (aspect kept, black bars), above the menu bar and Dock; the game window keeps focus underneath.
- **⌥⌘0** — stop processing or cancel video export.
- **DLSS → Show Controls** — return to the settings.

For a saved clip, select **Upload Video → Choose Video…**, adjust the effect,
then click **Export Video…**. The original file stays unchanged. Processing uses
local files; the Upload Video tab does not send clips to a server.

**Processing Size** is the neural network's working resolution. The displayed
or exported image keeps the source resolution. **Before / After** shows the
original on the left; set it to 0.00 for the full processed image.

**Smooth Motion** (Realtime, off by default) displays every captured frame at
once instead of only the frames the network has finished. The network keeps
refreshing at the chosen Processing Size; between refreshes its result is
carried along the scene motion with optical flow. Where motion cannot be
trusted, such as newly revealed areas, only the tone of the result is kept
until the next refresh. A capture that repeats the previous picture, as every
second one does when a 30 FPS game is captured at 60 FPS, costs no motion
estimate and is not redrawn. The header shows the display rate and the network
refresh rate separately. Video export always runs the network on every frame.

**Matrix Units** (shown on Macs whose GPU has them, M5 and later; on by default)
runs the network's window blocks on Metal 4 tensor operations. It is markedly
faster. Each matrix product is rounded once, where the reference kernels
accumulate in half-precision steps, so the output differs by rounding only.
Video export always uses the reference kernels.

**Tone Glide** (Smooth Motion, on by default) eases each new network result in
over two captures, so the picture does not jump in tone when a fresh result
lands. Turn it off to see each result exactly as the network returns it.

**Capture Size** sets how large the captured picture is before processing.
**Native** keeps the full Retina size and is the best choice for reading HUD
text. **Match Content** caps the capture at 1280, 1920 or 2560 px and scales the
overlay back up with a Catmull-Rom filter.

## Checks

Build and test the source without model weights or screen permissions:

```sh
./scripts/verify-source.sh
```

With the local model prepared and the app built:

```sh
./scripts/test.sh
dist/DLSS_5_APPLE_SILICON.app/Contents/MacOS/DLSS_5_APPLE_SILICON --video-test --output /tmp/dlss-video-tests
```

The GitHub workflow builds the Swift executable and runs model-independent unit
tests. It does not download weights, package a distributable app or publish artifacts.
Real inference and capture diagnostics require the local model and hardware.

[Validation and measured performance](docs/VALIDATION.md) ·
[Architecture](docs/ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md)

## Current limits

- Enhancement adds GPU work and latency; processing FPS is different from game FPS.
- SDR only. Video export requires even frame dimensions and a macOS-supported
  decoder. HDR, protected surfaces and unusual fullscreen behavior need further work.
- Video audio is mixed into stereo AAC. Captions, chapters and extra video tracks
  are not exported. Spout/Syphon and full Windows feature parity are not implemented.
- The reconstructed neural model is not guaranteed to match NVIDIA runtime
  output or its automatic masks. Individual games and long sessions need testing.
- First-frame processing includes kernel compilation and warmup.

## Credits and license

New application code is [MIT licensed](LICENSE). The original NeuralScreen
license is retained in [Resources](Resources/NeuralScreen-LICENSE.txt).
[MLX-DLSS](https://github.com/iamwavecut/MLX-DLSS) is vendored under
Apache-2.0; MLX Swift and other dependency notices are preserved separately.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Model weights and NVIDIA runtime files are not included in the source repository
and are not covered by this project's MIT license. Prepared local apps embed the
model, so the app bundle is also excluded from Git. No NVIDIA DLL executes on macOS.

[Changelog](CHANGELOG.md) 
