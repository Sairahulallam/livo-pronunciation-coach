# Livo Pronunciation Coach

Upload or record 30&ndash;45 seconds of English speech, get an overall pronunciation
score, and see exactly which words were unclear or mispronounced.

- `backend/` &mdash; FastAPI service. ASR via faster-whisper, phoneme-level
  comparison via a wav2vec2 phoneme recognizer + g2p, scored and returned as JSON.
- `frontend/` &mdash; a static, no-build-step HTML/CSS/JS page that records or
  uploads audio, enforces the 30&ndash;45s window client-side, and renders results.

See `ARCHITECTURE.md`/`ARCHITECTURE.docx` for the full design write-up (components,
model choices, scoring logic, DPDP compliance, trade-offs).

## 1. Run locally

### Backend

**macOS / Linux:**
```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng
uvicorn app.main:app --reload --port 8000
```

**Windows (PowerShell or cmd):**
```bat
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng
uvicorn app.main:app --reload --port 8000
```
(`source` is a bash-only command &mdash; on Windows use `venv\Scripts\activate` instead. If activation seems to do nothing, make sure you `cd backend` first, and confirm it worked by checking that your prompt is now prefixed with `(venv)`.)

First request will download the whisper (`base.en`, ~150MB) and phoneme
(`facebook/wav2vec2-lv-60-espeak-cv-ft`, ~1.2GB) models from Hugging Face &mdash;
give it a minute or two the first time. Check `http://localhost:8000/health`.

**Troubleshooting `pip install`:** `requirements.txt` intentionally uses `>=`
rather than exact `==` pins, because exact-pinned wheels (e.g. an old `torch`
build) sometimes don't exist yet for the newest Python release. If you still
hit a resolution error, the most reliable fix is to point the venv at
Python 3.11 or 3.12 instead of the very latest Python (`py -3.11 -m venv venv`
on Windows, if you have multiple Pythons installed via the Python launcher) &mdash;
the ML libraries here (torch, faster-whisper, transformers) are best-tested on
those versions. If a package still fails to install, install everything
*above* it in the file first (`pip install fastapi uvicorn[standard]
python-multipart faster-whisper`), then install the rest one at a time so you
can see exactly which package is the problem.

### Frontend
No build step. Just serve the folder statically, e.g.:
```bash
cd frontend
python -m http.server 5500
```
Open `http://localhost:5500`, then edit the `API_URL` constant at the bottom of
`index.html` to point at your backend (`http://localhost:8000` for local testing).

## 2. Deploy the backend (public URL)

The phoneme model needs more RAM than most free container tiers offer, so the
recommended free path is **Hugging Face Spaces (Docker)**, which gives generous
free CPU + RAM. Render/Railway/Fly work too if you're on a paid tier or disable
the phoneme model (see `ARCHITECTURE.md` &sect; Trade-offs) &mdash; the app falls
back gracefully to ASR-confidence-only scoring if the phoneme model can't load.

### Option A &mdash; Hugging Face Spaces (recommended, free)
1. Create a Space at huggingface.co/new-space &rarr; SDK: **Docker** &rarr; hardware: CPU basic (free).
2. Push this repo's `backend/` contents to the Space repo (the Space needs the
   Dockerfile at its root). Rename `backend/README_HF_SPACE.md` to `README.md`
   at the Space root so the Space picks up the required YAML metadata.
   ```bash
   git clone https://huggingface.co/spaces/<you>/<space-name>
   cp -r backend/* <space-name>/
   cp backend/README_HF_SPACE.md <space-name>/README.md
   cd <space-name> && git add . && git commit -m "deploy" && git push
   ```
3. Once it builds, your API is at `https://<you>-<space-name>.hf.space`.
   Test: `https://<you>-<space-name>.hf.space/health`.

### Option B &mdash; Render / Railway / Fly.io
1. New Web Service &rarr; connect this repo &rarr; root directory `backend/` &rarr; Docker deploy.
2. Set the service's health check path to `/health`.
3. Free tiers here are typically too small for the phoneme model (OOM). Either
   pick a plan with &ge;2GB RAM, or set `DISABLE_PHONEME_MODEL=1`-style change
   in `pipeline.py` (see comments) to run ASR-confidence-only mode, which fits
   in ~512MB.

## 3. Deploy the frontend (public URL)

Any static host works &mdash; Vercel is simplest:
```bash
cd frontend
npx vercel deploy --prod
```
Or drag-and-drop the `frontend/` folder into Netlify's dashboard. Before
deploying, set `API_URL` in `index.html` to your live backend URL.

## 4. Submit

- Live URL &rarr; your Vercel/Netlify frontend URL (make sure it's pointed at your
  live backend, not `localhost`).
- Source code &rarr; this repo's GitHub link.
- Architecture doc &rarr; `ARCHITECTURE.docx` (or the PDF export).
