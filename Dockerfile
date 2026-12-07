# F1 Lap Analytics Dashboard, for Google Cloud Run (or any container host).
#
# Build and run locally:
#   docker build -t f1-dashboard .
#   docker run --rm -p 8080:8080 f1-dashboard        # http://localhost:8080
#
# Deploy to Cloud Run (builds the image with Cloud Build from this directory):
#   gcloud run deploy f1-dashboard --source . --region us-east1 \
#       --memory 2Gi --cpu 2 --allow-unauthenticated
#
# The image serves the committed data in data/processed/ and data/replay/. It does not
# run the OpenF1 pipeline; rebuild data locally (python -m pipeline.build / analytics /
# replay), commit it, and redeploy.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code changes don't reinstall them
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Run as a non-root user
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

# Cloud Run sends traffic to $PORT (8080 by default).
# --preload loads the lap data once before forking, so workers share it (~620 MB per copy).
# --timeout 0 leaves request timeouts to Cloud Run.
ENV PORT=8080 \
    WEB_CONCURRENCY=2 \
    GUNICORN_THREADS=4
EXPOSE 8080
CMD exec gunicorn main:server \
    --bind 0.0.0.0:${PORT} \
    --workers ${WEB_CONCURRENCY} \
    --threads ${GUNICORN_THREADS} \
    --preload \
    --timeout 0 \
    --access-logfile -
