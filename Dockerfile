# Legal Document Review — OpenEnv
# Multi-stage build for minimal image size
# Compatible with Hugging Face Spaces

FROM python:3.11-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (HF Spaces requirement)
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Copy and install Python dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY env/           ./env/
COPY app.py         .
COPY openenv.yaml   .

# Inference script (optional — requires API keys at runtime)
COPY inference.py   .

# Fix ownership
RUN chown -R appuser:appuser /app

USER appuser

# Expose port (HF Spaces uses 7860)
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# Environment defaults
ENV PORT=7860
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Start the server
CMD ["python", "app.py"]
