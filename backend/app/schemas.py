from typing import List, Optional
from pydantic import BaseModel


class WordResult(BaseModel):
    word: str
    start: float
    end: float
    score: float                # 0-100, higher = better pronunciation
    issue: Optional[str] = None  # None if no issue, else a short label
    detail: Optional[str] = None  # human-readable explanation
    expected_phonemes: Optional[str] = None
    heard_phonemes: Optional[str] = None


class AnalyzeResponse(BaseModel):
    transcript: str
    overall_score: float
    duration_seconds: float
    words: List[WordResult]
    reference_text: Optional[str] = None
    notes: Optional[str] = None  # e.g. "phoneme model unavailable, used ASR-confidence fallback"


class ErrorResponse(BaseModel):
    error: str
