# ── Stage 1: Build Frontend ───────────────────────────────────────────────────
FROM node:18-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --production=false
COPY frontend/ ./
RUN npm run build

# ── Stage 2: Backend + ML ────────────────────────────────────────────────────
FROM python:3.10-slim

# System deps
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1-mesa-glx libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python deps
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy code
COPY backend/ /app/backend/
COPY ml/ /app/ml/

# Copy built frontend
COPY --from=frontend-build /app/frontend/build /app/frontend/build

# Create logs directory
RUN mkdir -p /app/backend/logs

ENV PYTHONPATH=/app/backend

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
