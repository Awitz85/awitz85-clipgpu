# awitz85 ClipGPU

Open-source pipeline that turns long Indonesian videos into vertical 9:16
clips with bilingual Indonesian–English burned-in captions. Built for
phone-first creators; the heavy work (Whisper transcription/translation,
scene detection, rendering) is designed to run as containerized batch jobs
on [Nosana](https://nosana.com)'s decentralized GPU network, and the exact
same code runs locally for free — no paid API keys.

## What it does

1. **Probe + scene detection** — ffprobe metadata, ffmpeg scene-cut timestamps.
2. **Transcribe + translate** — faster-whisper: Indonesian transcript and an
   English translation track (Whisper `translate` task), both timestamped.
3. **Highlight scoring** — sliding windows scored by speech density, hook
   keywords, and scene cuts; non-overlapping top clips are proposed with a
   human-readable reason for each pick.
4. **Render** — center-crop to 9:16 (720×1280), burn bilingual captions
   (Indonesian large/white, English smaller/yellow), faststart MP4.
5. **Report** — `report.json` with input info, scene cuts, clip scores and
   runtime, so cost per processed minute can be measured on GPU jobs.

Outputs per run: `clip-01.mp4`…, `transcript.id.srt`, `transcript.en.srt`,
`transcript.json`, per-clip `.ass`, `report.json`.

## Quick start (local, free)

Requires Python 3.10+ and ffmpeg.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m clipgpu your-video.mp4 --out out --clips 3 --clip-len 30 --model base
```

Options: `--model tiny|base|small|medium|large-v3-turbo`,
`--device cpu|cuda`, `--clips N`, `--clip-len SECONDS`.

## Run on Nosana

The `Dockerfile` builds the job container; `examples/nosana-job.json` is a
job definition template (replace the signed input URL, publish the image,
submit with the Nosana CLI/SDK). On a GPU node use
`--model large-v3-turbo --device cuda` for production quality; `base` on CPU
is the free local/demo tier.

## Demo (verified 2026-12-21)

Input: a 60-second 1920×1080 Indonesian narration video by the author
("kurcaci-gunung"). Command:

```bash
.venv/bin/python -m clipgpu kurcaci-gunung.mp4 --out demo-out --clips 2 --clip-len 30 --model base
```

Result: 2 vertical clips (720×1280; 30.0s and 19.5s), 12 Indonesian and
13 English caption segments, 1 scene cut detected, end-to-end runtime
~53s on a small CPU VM, $0 in API costs. Frame-checked: bilingual captions
are burned in and readable. See `demo-out/report.json` after a local run.

Honest limitations of this prototype: center crop (face-aware crop is
roadmap), `base` model mistranscribes some names/words (larger models on
GPU fix most of it), highlight scoring is heuristic (speech + keywords +
cuts), and there is no web UI yet — those are the grant milestones below.

## Roadmap (Nosana grant milestones)

1. **Weeks 1–4** — Containerized Whisper ID job on Nosana end-to-end,
   scene detection + 9:16 crop + subtitle burn-in, minimal upload/status/
   download web UI, published cost per processed minute.
2. **Weeks 5–8** — Highlight proposals with reasons, bilingual caption
   polish, caption/hashtag drafts, beta with real creator videos.
3. **Weeks 9–12** — Public beta for Indonesian creators, MIT open-source
   release with Nosana job definitions + deployment guide, public usage
   dashboard (jobs, GPU-minutes, cost/minute).

## Tests

```bash
.venv/bin/python tests/test_pipeline.py
```

## License

MIT — see `LICENSE`. By Farid Febriyanto ([@awitz85](https://github.com/Awitz85)).
Only process videos you own or have the rights to.
