# Deployment Guide — Demand Forecasting & Inventory Optimization

## Running Locally (no Docker)

### 1. Install dependencies

```bash
cd "capstone project"          # navigate to the project root
pip install -r requirements.txt
```

> **TensorFlow is optional.** If you don't need the Transformer model, comment out
> the `tensorflow` lines in `requirements.txt` before installing.

### 2. Launch the app

```bash
streamlit run app/streamlit_app.py
```

Open your browser at **http://localhost:8501**.

---

## Running with Docker

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine on Linux)
- The `data/` directory must exist at the project root with the raw and processed
  data files — the container reads them via a volume mount, so they are **not**
  baked into the image.

### 1. Build the image

```bash
docker build -t demand-forecasting:latest .
```

### 2. Run the container

```bash
docker run -p 8501:8501 \
  -v "$(pwd)/data:/app/data:ro" \
  demand-forecasting:latest
```

Open your browser at **http://localhost:8501**.

> **Windows (PowerShell):** Replace `$(pwd)` with `${PWD}`:
> ```powershell
> docker run -p 8501:8501 -v "${PWD}/data:/app/data:ro" demand-forecasting:latest
> ```

---

## Running with Docker Compose (recommended for persistent deployments)

```bash
# Start
docker compose up --build -d

# View logs
docker compose logs -f

# Stop
docker compose down
```

The compose file (`docker-compose.yml`) at the project root mounts `./data` as a
read-only volume so you can update the data files on the host without rebuilding
the image.

App is accessible at **http://localhost:8501**.

---

## Volume mount explained

```
./data  →  /app/data  (read-only inside the container)
```

This covers:
- `data/raw/` — BLS CPI-U XLSX, Census retail XLSX, BEA disposable income CSV
- `data/processed/` — pre-merged sales + macro CSV, calendar, sell prices

If you add or update data files, simply restart the container — no rebuild needed.

---

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `STREAMLIT_SERVER_PORT` | `8501` | Port Streamlit listens on |
| `STREAMLIT_SERVER_ADDRESS` | `0.0.0.0` | Bind address (all interfaces) |
| `STREAMLIT_SERVER_HEADLESS` | `true` | Disable browser auto-open |
| `STREAMLIT_SERVER_FILE_WATCHER_TYPE` | `none` | Disable hot-reload in container |

Override any of these with `-e VAR=value` in `docker run` or in the `environment`
section of `docker-compose.yml`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: src` | Make sure you run from the project root, not from `app/` |
| TensorFlow import errors | Comment out tensorflow lines in `requirements.txt` — it's optional |
| Container can't read data files | Check that `./data` exists on the host and the volume mount path is correct |
| Port 8501 already in use | Change the host port: `-p 8502:8501` |
