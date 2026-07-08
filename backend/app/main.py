import logging
import os
import tempfile
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .pipeline import convert_to_wav_16k_mono, read_duration_seconds, run_pipeline
from .schemas import AnalyzeResponse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("main")

MIN_DURATION = 30.0
MAX_DURATION = 45.0
DURATION_TOLERANCE = 1.5  # small buffer for container/encoding rounding
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB safety cap

app = FastAPI(title="Livo Pronunciation Assessment API")

# CORS: wide open on purpose since this is a stateless public demo endpoint
# with no auth and no persisted user data. Tighten to specific origins
# (your deployed frontend URL) before treating this as production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=None)
async def analyze(audio: UploadFile = File(...), reference_text: Optional[str] = Form(None)):
    suffix = os.path.splitext(audio.filename or "")[1] or ".wav"
    data = await audio.read()

    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse(status_code=400, content={"error": "File too large. Max 15 MB."})

    tmp_path = None
    wav_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        # Decode whatever format was uploaded (mp3, m4a, webm/opus, ogg, ...)
        # into a clean 16kHz mono WAV via ffmpeg. soundfile/libsndfile alone
        # cannot reliably decode mp3 or many webm variants, so this must run
        # before duration checking or the AI pipeline touches the file.
        try:
            wav_path = convert_to_wav_16k_mono(tmp_path)
        except Exception:
            log.exception("audio decode failed")
            return JSONResponse(status_code=400, content={
                "error": "Could not decode this audio file. Make sure it's a valid WAV, MP3, M4A, or WEBM "
                         "file, and that the server has ffmpeg installed (see README's 'ffmpeg' setup note)."
            })

        # Duration is enforced server-side too -- never trust the client alone.
        try:
            duration = read_duration_seconds(wav_path)
        except Exception:
            return JSONResponse(status_code=400, content={
                "error": "Could not read this audio file after decoding. Please try a different recording."
            })

        if duration < (MIN_DURATION - DURATION_TOLERANCE) or duration > (MAX_DURATION + DURATION_TOLERANCE):
            return JSONResponse(status_code=400, content={
                "error": f"Audio must be 30-45 seconds long. Yours was {duration:.1f}s."
            })

        result = run_pipeline(wav_path, reference_text=reference_text)
        return AnalyzeResponse(**result)

    except Exception:
        log.exception("analysis failed")
        return JSONResponse(status_code=500, content={"error": "Analysis failed. Please try a different recording."})

    finally:
        # DPDP-relevant: the uploaded audio and every temp copy of it (the raw
        # upload and the converted WAV) are deleted immediately after
        # processing. Nothing is written to a database, logged verbatim, or
        # persisted to disk beyond this request's lifetime.
        for p in (tmp_path, wav_path):
            if p and os.path.exists(p):
                os.remove(p)
        del data
