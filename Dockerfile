FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for librosa/audio
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-api.txt

# Copy application code
COPY api.py predict.py measure.py report_generator.py model*.pth ./
COPY samples/ ./samples/
COPY frontend/ ./frontend/

# Cloud Run injects $PORT
ENV PORT=8080
EXPOSE 8080

CMD exec uvicorn api:app --host 0.0.0.0 --port $PORT
