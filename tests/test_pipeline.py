"""Unit tests for the pure-logic parts (no ffmpeg/Whisper needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clipgpu.pipeline import Segment, score_candidates, write_ass_bilingual, ClipCandidate


def test_scoring_picks_speech_dense_window():
    segs = [Segment(float(i * 5), float(i * 5 + 4),
                    "ini penting ternyata rahasia cara berhasil " * 2)
            for i in range(12)]
    cands = score_candidates(segs, scenes=[10.0, 40.0], duration=60.0,
                             target_len=30.0, count=2)
    assert 1 <= len(cands) <= 2
    assert all(c.end - c.start >= 8 for c in cands)
    # non-overlapping
    if len(cands) == 2:
        assert cands[0].end <= cands[1].start


def test_no_speech_fallback():
    cands = score_candidates([], scenes=[20.0], duration=60.0, count=2)
    assert cands and cands[0].start == 0.0


def test_ass_bilingual(tmp_path=None):
    import tempfile
    out = Path(tempfile.mkdtemp()) / "clip.ass"
    clip = ClipCandidate(0.0, 30.0, 1.0, "test")
    write_ass_bilingual([Segment(1.0, 4.0, "Halo dunia")],
                        [Segment(1.0, 4.0, "Hello world")], clip, out)
    text = out.read_text(encoding="utf-8")
    assert "Halo dunia" in text and "Hello world" in text
    assert "Style: ID" in text and "Style: EN" in text


if __name__ == "__main__":
    test_scoring_picks_speech_dense_window()
    test_no_speech_fallback()
    test_ass_bilingual()
    print("all tests passed")
