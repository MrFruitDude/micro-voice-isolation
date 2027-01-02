# Micro Studio App (Pure Blood)

Native macOS desktop app written 100% in **Blood (`0.0.28`)** using `pkg/ui`, `pkg/ui.app`, and `pkg/ui.desktop`.

## What it does

- **Accepts any audio or video format** (`MP4`, `MOV`, `MKV`, `WebM`, `AVI`, `MP3`, `M4A`, `AAC`, `WAV`, `FLAC`, `OGG`, `Opus`, Voice Memos, Plaud recordings, etc.) via `ffmpeg` decoding to 16 kHz mono PCM.
- **Separates every speaker** onto their own track (`speaker-1.wav`, `speaker-2.wav`, …, `noise.wav`) in the background using `micro-studio` without blocking the UI.
- **Live multi-track mixer & waveform player** in pure Blood:
  - Play / Pause (`Space`), Restart (`R`), interactive scrubber, and **Original vs. Isolated Mix** A/B toggle.
  - Per-track **Solo (`S`)**, **Mute (`M`)**, and **Volume (`0%–200%`)** controls with live low-latency mixing.
  - Color-coded GPU-rendered waveforms per speaker with a live playhead.
  - **Export Mix… (`Cmd+E`)** writes your exact custom mix to `.wav`, and **Show Tracks** reveals all isolated stems in Finder.
- **Open files your way:** click the drop zone (`Cmd+O`), paste any file copied in Finder (`Cmd+V`), paste a path into the top bar + `Enter`, or pass any file as a CLI argument (`./micro-studio-app /path/to/video.mp4`).

## Build & Run

```sh
cd app
blood check && blood lint && blood test --engine vm
blood build --opt -o micro-studio-app
./micro-studio-app
# or launch directly on any audio/video file:
./micro-studio-app ~/Movies/meeting.mp4
```
