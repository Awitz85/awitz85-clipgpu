"""awitz85 ClipGPU — open clipping & bilingual caption pipeline."""
from .pipeline import process, score_candidates, Segment

__all__ = ["process", "score_candidates", "Segment"]
__version__ = "0.1.0"
