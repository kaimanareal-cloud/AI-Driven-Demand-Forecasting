# ── Base image ────────────────────────────────────────────────────────────────
FROM python:3.11-slim

# System deps (for openpyxl / lxml / some numpy builds)
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies (layer-cached separately from source) ─────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application source ────────────────────────────────────────────────────────
COPY . .

# ── Streamlit port ────────────────────────────────────────────────────────────
EXPOSE 8501

# Disable Streamlit's file watcher in production (not needed in a container)
ENV STREAMLIT_SERVER_FILE_WATCHER_TYPE=none

# ── Entrypoint ────────────────────────────────────────────────────────────────
CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
