import difflib
import logging
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf

from .phoneme_map import arpabet_to_ipa
from .schemas import WordResult

log = logging.getLogger("pipeline")

# ---------------------------------------------------------------------------
# Lazy-loaded singletons. Loading these at import time would slow container
# startup / health checks, so we load on first use and cache the result.
# ---------------------------------------------------------------------------
_whisper_model = None
_phoneme_processor = None
_phoneme_model = None
_g2p = None
_phoneme_model_failed = False

WHISPER_MODEL_NAME = "base.en"
PHONEME_MODEL_NAME = "facebook/wav2vec2-lv-60-espeak-cv-ft"


def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        log.info("Loading whisper model %s", WHISPER_MODEL_NAME)
        _whisper_model = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8")
    return _whisper_model


def get_phoneme_model():
    """Returns (processor, model) or (None, None) if unavailable/OOM."""
    global _phoneme_processor, _phoneme_model, _phoneme_model_failed
    if _phoneme_model_failed:
        return None, None
    if _phoneme_model is None:
        try:
            import torch  # noqa: F401
            from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
            log.info("Loading phoneme model %s", PHONEME_MODEL_NAME)
            _phoneme_processor = Wav2Vec2Processor.from_pretrained(PHONEME_MODEL_NAME)
            _phoneme_model = Wav2Vec2ForCTC.from_pretrained(PHONEME_MODEL_NAME)
            _phoneme_model.eval()
        except Exception:
            log.exception("Phoneme model failed to load, falling back to ASR-confidence-only scoring")
            _phoneme_model_failed = True
            return None, None
    return _phoneme_processor, _phoneme_model


def get_g2p():
    global _g2p
    if _g2p is None:
        from g2p_en import G2p
        _g2p = G2p()
    return _g2p


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def read_duration_seconds(path: str) -> float:
    info = sf.info(path)
    return info.frames / float(info.samplerate)


def convert_to_wav_16k_mono(input_path: str) -> str:
    """Use ffmpeg (via pydub) to decode ANY input format (mp3, m4a, webm/opus,
    ogg, flac, wav, ...) into a clean 16kHz mono WAV. soundfile/libsndfile
    alone cannot reliably decode mp3 or many webm variants, so this conversion
    step runs first, before any other audio handling."""
    from pydub import AudioSegment
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_frame_rate(16000).set_channels(1)
    out_path = input_path + "_conv.wav"
    audio.export(out_path, format="wav")
    return out_path


def load_mono_16k(path: str) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(path, always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import librosa
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=16000)
        sr = 16000
    return audio.astype(np.float32), sr


# ---------------------------------------------------------------------------
# ASR
# ---------------------------------------------------------------------------

def transcribe(path: str):
    """Returns (full_text, list of {word, start, end, probability})."""
    model = get_whisper_model()
    segments, _info = model.transcribe(path, word_timestamps=True, language="en")
    words = []
    text_parts = []
    for seg in segments:
        text_parts.append(seg.text.strip())
        if seg.words:
            for w in seg.words:
                words.append({
                    "word": w.word.strip(),
                    "start": w.start,
                    "end": w.end,
                    "probability": float(w.probability),
                })
    return " ".join(text_parts).strip(), words


# ---------------------------------------------------------------------------
# Phoneme recognition (CTC frame decode with timestamps)
# ---------------------------------------------------------------------------

def phoneme_timeline(audio: np.ndarray, sr: int):
    """Returns list of (phoneme_token, start_time, end_time), or [] if model unavailable."""
    processor, model = get_phoneme_model()
    if model is None:
        return []

    import torch

    inputs = processor(audio, sampling_rate=sr, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(inputs.input_values).logits
    pred_ids = torch.argmax(logits, dim=-1)[0].tolist()

    id_to_token = {v: k for k, v in processor.tokenizer.get_vocab().items()}
    pad_token = processor.tokenizer.pad_token or "<pad>"
    n_frames = len(pred_ids)
    audio_seconds = len(audio) / float(sr)
    frame_duration = audio_seconds / max(n_frames, 1)

    # standard CTC collapse: merge repeated frame ids, drop pad/blank
    timeline = []
    prev_id = None
    seg_start = 0
    for i, pid in enumerate(pred_ids):
        if pid != prev_id:
            if prev_id is not None:
                token = id_to_token.get(prev_id, "")
                if token and token != pad_token and token != "|":
                    timeline.append((token, seg_start * frame_duration, i * frame_duration))
            seg_start = i
            prev_id = pid
    if prev_id is not None:
        token = id_to_token.get(prev_id, "")
        if token and token != pad_token and token != "|":
            timeline.append((token, seg_start * frame_duration, n_frames * frame_duration))
    return timeline


def phonemes_in_window(timeline, start: float, end: float, pad: float = 0.05) -> List[str]:
    return [tok for tok, ts, te in timeline if te >= start - pad and ts <= end + pad]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def normalized_similarity(a: List[str], b: List[str]) -> float:
    """1.0 = identical phoneme sequences, 0.0 = completely different."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    sm = difflib.SequenceMatcher(None, a, b)
    edit_ops = sum(1 for op in sm.get_opcodes() if op[0] != "equal")
    max_len = max(len(a), len(b))
    matches = sm.ratio()  # 0..1, already accounts for edit distance well
    return matches


def score_word(word: str, start: float, end: float, asr_prob: float,
               timeline) -> WordResult:
    g2p = get_g2p()
    expected_arpa = [p for p in g2p(word) if p.strip() and p not in (".", ",", "!", "?")]
    expected_ipa = arpabet_to_ipa(expected_arpa)

    heard_tokens = phonemes_in_window(timeline, start, end) if timeline else []

    if timeline:
        phon_sim = normalized_similarity(expected_ipa, heard_tokens)
        final = 100.0 * (0.6 * phon_sim + 0.4 * asr_prob)
    else:
        # fallback: ASR confidence only
        final = 100.0 * asr_prob

    final = max(0.0, min(100.0, final))

    issue, detail = None, None
    if not heard_tokens and timeline:
        issue = "no clear speech detected"
        detail = "Little to no acoustic signal was found in this word's expected time window."
        final = min(final, 35.0)
    elif final < 55:
        issue = "mispronounced word"
        detail = f"Sounds heard differed noticeably from the expected pronunciation of '{word}'."
    elif final < 78:
        issue = "unclear segment"
        detail = "Recognizable but noticeably off from a clear native-like pronunciation."

    return WordResult(
        word=word, start=round(start, 2), end=round(end, 2), score=round(final, 1),
        issue=issue, detail=detail,
        expected_phonemes=" ".join(expected_ipa) if timeline else None,
        heard_phonemes=" ".join(heard_tokens) if timeline else None,
    )


def align_with_reference(hyp_words: List[str], ref_words: List[str]):
    """Returns a dict mapping hyp word index -> forced issue/detail when the
    reference-text alignment finds a substitution/omission at that position."""
    forced = {}
    sm = difflib.SequenceMatcher(None, [w.lower() for w in ref_words], [w.lower() for w in hyp_words])
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace":
            for j in range(j1, j2):
                forced[j] = ("said a different word than scripted",
                             f"Expected roughly '{' '.join(ref_words[i1:i2])}' here.")
        elif tag == "insert":
            for j in range(j1, j2):
                forced[j] = ("extra/filler word", "This word does not appear in the reference text.")
        # 'delete' (a reference word was skipped entirely) has no hyp index to attach to;
        # it is surfaced separately in the response via `notes`.
    return forced


def run_pipeline(path: str, reference_text: Optional[str] = None):
    duration = read_duration_seconds(path)
    transcript, asr_words = transcribe(path)
    audio, sr = load_mono_16k(path)
    timeline = phoneme_timeline(audio, sr)

    results = []
    for w in asr_words:
        clean_word = "".join(ch for ch in w["word"] if ch.isalpha() or ch == "'")
        if not clean_word:
            continue
        results.append(score_word(clean_word, w["start"], w["end"], w["probability"], timeline))

    notes = None
    if not timeline:
        notes = ("Phoneme model unavailable in this environment (memory/load constraint); "
                  "scores fall back to ASR word-confidence only.")

    if reference_text and reference_text.strip():
        ref_words = [w for w in reference_text.strip().split() if w]
        hyp_words = [r.word for r in results]
        forced = align_with_reference(hyp_words, ref_words)
        for idx, (issue, detail) in forced.items():
            if idx < len(results):
                results[idx].issue = issue
                results[idx].detail = detail
                results[idx].score = min(results[idx].score, 40.0)

        sm = difflib.SequenceMatcher(None, [w.lower() for w in ref_words], [w.lower() for w in hyp_words])
        skipped = [ref_words[i1:i2] for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag == "delete"]
        skipped_flat = [w for grp in skipped for w in grp]
        if skipped_flat:
            skip_note = f"Words from the reference text that were not detected at all: {', '.join(skipped_flat)}."
            notes = f"{notes} {skip_note}" if notes else skip_note

    overall = round(sum(r.score for r in results) / len(results), 1) if results else 0.0

    return {
        "transcript": transcript,
        "overall_score": overall,
        "duration_seconds": round(duration, 2),
        "words": results,
        "reference_text": reference_text,
        "notes": notes,
    }
