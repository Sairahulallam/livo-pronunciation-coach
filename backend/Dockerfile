FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# g2p_en needs the CMU pronouncing dictionary + averaged_perceptron_tagger from nltk
RUN python -m nltk.downloader cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng

COPY app ./app

# Hugging Face Spaces (Docker SDK) expects the app to listen on 7860.
# Render/Fly/Railway will pass $PORT; we honor that if set.
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
