"""awitz85 ClipGPU prototype pipeline.

Long video -> vertical 9:16 clips with bilingual ID/EN burned-in captions.
Runs fully locally / on a GPU job (Nosana) with no paid API keys:
  - faster-whisper (Whisper) for Indonesian transcription + English translation
  - ffmpeg scene detection, center crop to 9:16, ASS subtitle burn-in
  - highlight scoring from speech density + keywords + scene cuts
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

KEYWORDS_ID = {
    "penting", "rahasia", "ternyata", "akhirnya", "tiba-tiba", "jangan",
    "cara", "tips", "uang", "gratis", "viral", "lucu", "kaget", "berhasil",
    "gagal", "pertama", "terbaik", "wajib", "harus", "kenapa", "bagaimana",
}


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class ClipCandidate:
    start: float
    end: float
    score: float
    reason: str


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def probe(path: Path) -> dict:
    out = run(["ffprobe", "-v", "error", "-show_entries",
               "format=duration,size", "-show_entries",
               "stream=codec_type,width,height,codec_name",
               "-of", "json", str(path)])
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {out.stderr.strip()}")
    data = json.loads(out.stdout)
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), {})
    return {
        "duration": float(data["format"]["duration"]),
        "size_bytes": int(data["format"].get("size", 0)),
        "width": video.get("width"),
        "height": video.get("height"),
        "has_audio": any(s["codec_type"] == "audio" for s in data["streams"]),
    }


def detect_scenes(path: Path, threshold: float = 0.35) -> list[float]:
    """Return scene-cut timestamps via ffmpeg's scene score."""
    out = run(["ffmpeg", "-i", str(path), "-filter:v",
               f"select='gt(scene,{threshold})',showinfo",
               "-f", "null", "-"])
    times = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", out.stderr)]
    return sorted(set(round(t, 3) for t in times))


def extract_wav(video: Path, wav: Path) -> Path:
    out = run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1",
               "-ar", "16000", str(wav)])
    if out.returncode != 0:
        raise RuntimeError(f"audio extract failed: {out.stderr[-500:]}")
    return wav


def transcribe(wav: Path, model_name: str, language: str = "id",
               device: str = "cpu") -> tuple[list[Segment], list[Segment]]:
    """Indonesian transcript + English translation (Whisper translate task)."""
    from faster_whisper import WhisperModel

    compute = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_name, device=device, compute_type=compute)

    def _run(task: str) -> list[Segment]:
        segments, _info = model.transcribe(
            str(wav), language=language, task=task, vad_filter=True,
            word_timestamps=False)
        return [Segment(round(s.start, 3), round(s.end, 3), s.text.strip())
                for s in segments if s.text.strip()]

    return _run("transcribe"), _run("translate")


def score_candidates(segments: list[Segment], scenes: list[float],
                     duration: float, target_len: float = 30.0,
                     count: int = 3) -> list[ClipCandidate]:
    """Sliding windows over the transcript, scored by speech + hooks + cuts."""
    if not segments:
        # No speech: fall back to even windows anchored on scene cuts.
        starts = [0.0] + [s for s in scenes if s + 5 < duration]
        cands = [ClipCandidate(s, min(s + target_len, duration), 0.1,
                               "no speech detected; scene-anchored window")
                 for s in starts]
        return _dedupe(cands, count)

    cands: list[ClipCandidate] = []
    for seg in segments:
        start = max(0.0, seg.start - 0.5)
        end = min(duration, start + target_len)
        if end - start < 8:  # too short to be a clip
            continue
        inside = [s for s in segments if s.start >= start and s.start < end]
        words = sum(len(s.text.split()) for s in inside)
        speech_density = words / max(end - start, 1)
        text = " ".join(s.text.lower() for s in inside)
        hits = sum(1 for k in KEYWORDS_ID if k in text)
        cuts = sum(1 for t in scenes if start <= t < end)
        score = speech_density + 0.35 * hits + 0.15 * cuts
        reason = (f"{words} words, {speech_density:.1f} w/s, "
                  f"{hits} hook keywords, {cuts} scene cuts")
        cands.append(ClipCandidate(round(start, 3), round(end, 3),
                                   round(score, 3), reason))
    cands.sort(key=lambda c: c.score, reverse=True)
    return _dedupe(cands, count)


def _dedupe(cands: list[ClipCandidate], count: int) -> list[ClipCandidate]:
    picked: list[ClipCandidate] = []
    for c in cands:
        if any(not (c.end <= p.start or c.start >= p.end) for p in picked):
            continue
        picked.append(c)
        if len(picked) >= count:
            break
    return sorted(picked, key=lambda c: c.start)


def _ass_time(t: float) -> str:
    t = max(t, 0.0)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _srt_time(t: float) -> str:
    t = max(t, 0.0)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"


def _clean(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def write_srt(segments: list[Segment], path: Path, offset: float = 0.0) -> None:
    lines = []
    for i, s in enumerate(segments, 1):
        lines += [str(i),
                  f"{_srt_time(s.start - offset)} --> {_srt_time(s.end - offset)}",
                  s.text, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _chunk(seg: Segment, max_chars: int = 42) -> list[Segment]:
    """Split long caption into short lines, time split proportionally."""
    words = seg.text.split()
    if len(seg.text) <= max_chars or len(words) < 2:
        return [seg]
    lines, cur = [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > max_chars:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    total = sum(len(l) for l in lines) or 1
    out, t = [], seg.start
    for line in lines:
        dur = (seg.end - seg.start) * len(line) / total
        out.append(Segment(round(t, 3), round(t + dur, 3), line))
        t += dur
    return out


def write_ass_bilingual(id_segs: list[Segment], en_segs: list[Segment],
                        clip: ClipCandidate, path: Path,
                        width: int = 720, height: int = 1280) -> None:
    """ASS with Indonesian (large, white) + English (smaller, yellow) lines."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: ID,DejaVu Sans,44,&H00FFFFFF,&H00000000,&H64000000,-1,1,3,1,2,40,40,170
Style: EN,DejaVu Sans,34,&H0000E5FF,&H00000000,&H64000000,0,1,3,1,2,40,40,95

[Events]
Format: Layer, Start, End, Style, Text
"""
    events = []
    for style, segs in (("ID", id_segs), ("EN", en_segs)):
        for raw in segs:
            for s in _chunk(raw):
                if s.end <= clip.start or s.start >= clip.end:
                    continue
                start = max(s.start, clip.start) - clip.start
                end = min(s.end, clip.end) - clip.start
                events.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},"
                              f"{style},{_clean(s.text)}")
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def render_clip(video: Path, clip: ClipCandidate, ass: Path, out: Path,
                width: int = 720, height: int = 1280) -> None:
    """Center-crop to 9:16, scale, burn bilingual captions."""
    vf = (f"crop='min(iw,ih*9/16)':'min(ih,iw*16/9)',"
          f"scale={width}:{height},ass={ass}")
    cmd = ["ffmpeg", "-y", "-ss", str(clip.start), "-i", str(video),
           "-t", str(round(clip.end - clip.start, 3)),
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
           str(out)]
    res = run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"render failed: {res.stderr[-800:]}")


def process(video: Path, out_dir: Path, clips: int = 3, model: str = "base",
            clip_len: float = 30.0, device: str = "cpu") -> dict:
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe(video)
    if not info["has_audio"]:
        raise RuntimeError("input video has no audio track")

    scenes = detect_scenes(video)
    wav = extract_wav(video, out_dir / "audio-16k.wav")
    id_segs, en_segs = transcribe(wav, model, device=device)
    candidates = score_candidates(id_segs, scenes, info["duration"],
                                  target_len=clip_len, count=clips)

    write_srt(id_segs, out_dir / "transcript.id.srt")
    write_srt(en_segs, out_dir / "transcript.en.srt")
    (out_dir / "transcript.json").write_text(json.dumps(
        {"id": [asdict(s) for s in id_segs],
         "en": [asdict(s) for s in en_segs]}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    rendered = []
    for i, clip in enumerate(candidates, 1):
        ass = out_dir / f"clip-{i:02d}.ass"
        write_ass_bilingual(id_segs, en_segs, clip, ass)
        out = out_dir / f"clip-{i:02d}.mp4"
        render_clip(video, clip, ass, out)
        rendered.append({**asdict(clip), "file": out.name,
                         "probe": probe(out)})

    report = {
        "tool": "awitz85 ClipGPU prototype",
        "input": {"file": video.name, **info},
        "model": model, "device": device,
        "scene_cuts": scenes,
        "segments_id": len(id_segs), "segments_en": len(en_segs),
        "clips": rendered,
        "runtime_seconds": round(time.time() - started, 1),
        "cost_per_processed_minute_usd": 0.0,
        "note": "Local/GPU-job run, no paid APIs. On Nosana this same "
                "container runs as a batch job; cost = GPU-seconds used.",
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="clipgpu",
        description="Long video -> 9:16 clips with bilingual ID/EN captions")
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, default=Path("clipgpu-out"))
    p.add_argument("--clips", type=int, default=3)
    p.add_argument("--clip-len", type=float, default=30.0)
    p.add_argument("--model", default="base",
                   help="Whisper model: tiny/base/small/medium/large-v3-turbo")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args(argv)
    if not args.video.exists():
        print(f"input not found: {args.video}", file=sys.stderr)
        return 2
    report = process(args.video, args.out, clips=args.clips,
                     model=args.model, clip_len=args.clip_len,
                     device=args.device)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
