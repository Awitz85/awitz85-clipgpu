# ClipGPU job container — same image runs locally and as a Nosana GPU job.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY clipgpu ./clipgpu

# Usage: docker run -v "$PWD:/data" clipgpu /data/input.mp4 --out /data/out --device cuda
ENTRYPOINT ["python", "-m", "clipgpu"]
