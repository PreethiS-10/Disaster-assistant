# ── AI Disaster Response Assistant — Dockerfile ──────────────────────────────
FROM python:3.11-slim

# Metadata
LABEL maintainer="disaster-ai"
LABEL description="AI Disaster Response Assistant"

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Create log and data dirs
RUN mkdir -p logs data/guidelines

# Expose ports
EXPOSE 8000 8501

# Default: run both backend + dashboard with a shell script
COPY docker-entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
