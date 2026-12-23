# Wearify

Full-stack virtual clothing try-on web application built with React, Flask, SQLAlchemy, and FASHN VTON v1.5. Inference runs locally on Apple Silicon (MPS) with no paid APIs.

## Demo

Static studio demo assets included in `frontend/src/assets/demo/`:

| Base Person | Garment | Try-On Preview |
| :---: | :---: | :---: |
| <img src="frontend/src/assets/demo/profile-photo.jpg" alt="Static demo base person photo" width="220" /> | <img src="frontend/src/assets/demo/garment-photo.jpg" alt="Static demo garment photo" width="220" /> | <img src="frontend/src/assets/demo/tryon-result.jpg" alt="Static demo try-on preview" width="220" /> |

## Key Features

- **Auth and isolation:** Bcrypt password hashing, Bearer JWT auth, database-backed logout revocation (`token_blocklist`), and per-user ownership checks on all records and private image streams.
- **Body photo validation:** Categorized profile photos (`full_body_front`, `side_angled`, `upper_body`) validated with image checks and MediaPipe Pose Landmarker reports.
- **Garment wardrobe:** Six categories (`t_shirts`, `shirts`, `trousers`, `jeans`, `dresses`, `jackets`) with `auto`/`flat-lay`/`model` classification and segmented/thumbnail/mask variants.
- **Virtual try-on studio:** Generates `upper_body`, `lower_body`, and `dresses` previews with FASHN VTON v1.5 (20 steps, CFG 1.5, `576x768`), identity-preserving compositing, Fitting Mirror and Compare views, history, and PNG download.
- **Safe single-worker queue:** FIFO `ThreadPoolExecutor(max_workers=1)` capped at 5 queued jobs per user, startup crash recovery, and MPS memory flush/abort guards.
- **Fallback adapter:** CatVTON (`local_catvton`) remains available behind the swappable `VTONModelAdapter` interface; `mock` is used for tests and disabled in production.

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| Frontend | React 19, Vite 8, React Router 7, Tailwind CSS 4, ESLint 10 |
| Backend | Python 3.11+ (tested on 3.11.7), Flask 3.1.3, Flask-SQLAlchemy 3.1.1, Flask-JWT-Extended 4.7.4, Flask-Bcrypt 1.0.1, Flask-CORS 5.0.1 |
| Database | SQLite (development) / PostgreSQL URI support (production) |
| AI / Vision | PyTorch 2.14.1 (MPS), torchvision 0.29.1, einops 0.8.2, onnxruntime 1.32.0, diffusers 0.43.0, transformers 5.26.0, safetensors 0.8.0, MediaPipe 0.10.21, OpenCV 4.14.0, Pillow 11.3.0 |
| Tests | pytest 8.4.2 (85 tests) |

## Architecture

```mermaid
flowchart LR
    FE["React + Vite (:5173)"] -->|"REST + JWT (/api)"| API["Flask API (:5001)"]
    API --> DB[("SQLite / PostgreSQL")]
    API --> Q["FIFO Worker (max_workers=1)"]
    Q --> VTON["FASHN v1.5 (MPS) / CatVTON"]
    VTON --> DB
```

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the full architecture diagram, database ER diagram, REST API reference, repository tree, and environment variable table.

## Quick Start

### Prerequisites

- macOS on Apple Silicon (tested on MacBook Air M2, 8 GB RAM, macOS 27.2.1) for local MPS inference.
- Python 3.11+ and Node.js `^20.19.0 || >=22.12.0` (required by Vite 8.4.1; tested on Node 24.14.1, npm 11.11.0).
- At least 10 GiB free disk space before downloading model weights.

### 1. Install dependencies

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -r requirements-ai.txt
pip install --no-cache-dir -r requirements-vton.txt
pip install -r requirements-fashn.txt
```

`mediapipe==0.10.21` uses `--no-deps` to preserve prebuilt Apple Silicon OpenCV wheels. `requirements-vton.txt` pins `torch>=2.6.0,<2.15.0`.

### 2. Model weights (local only, gitignored)

Download MediaPipe Pose Landmarker (9.0 MB):

```bash
mkdir -p ../ai_engine/models
curl -fsSL -o ../ai_engine/models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

Place try-on weights under `ai_engine/checkpoints/` matching the manifests in `ai_engine/tryon/checkpoints.py`:
- `fashn-vton/` (`model.safetensors`, `dwpose/yolox_l.onnx`, `dwpose/dw-ll_ucoco_384.onnx`)
- `fashn-human-parser/` (`config.json`, `preprocessor_config.json`, `model.safetensors`)
- Optional fallback: `catvton/`, `sd15-inpainting/`, `sd-vae-ft-mse/`

### 3. Environment setup

```bash
cp .env.example .env
python3 -c "import secrets; print(secrets.token_hex(32))"
python3 -c "import secrets; print(secrets.token_hex(32))"
```

Set `SECRET_KEY` and `JWT_SECRET_KEY` in `backend/.env` to those two distinct values. The app refuses to start if either is missing. Defaults use `VTON_PROVIDER=local_fashn` and `FASHN_DTYPE=float16` (override with `FASHN_DTYPE=bfloat16`). See [PROJECT_REPORT.md](PROJECT_REPORT.md#31-environment-variables-backendconfigpy) for all variables.

### 4. Run

```bash
# Terminal 1 — Flask API (port 5001 matches frontend/vite.config.js)
cd /path/to/wearify
MPLCONFIGDIR=/tmp PORT=5001 backend/.venv/bin/python backend/run.py

# Terminal 2 — Vite frontend
cd /path/to/wearify/frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

Check `http://127.0.0.1:5001/api/health` and `http://127.0.0.1:5173/api/health`, then open `http://127.0.0.1:5173`.

The backend uses port `5001` because macOS AirPlay Receiver often occupies port `5000`.

### 5. Test

```bash
MPLCONFIGDIR=/tmp backend/.venv/bin/pytest backend/tests
cd frontend && npm run lint && npm run build
```

85 backend tests collected and passing (in-memory SQLite with mock VTON provider).

## Performance

Measured sequentially on MacBook Air M2 (8 GB RAM, PyTorch 2.14.1, macOS 27.2.1), `seed=42`, 20 steps, CFG 1.5, `time_shift_mu=1.5`, `576x768`:

| Dtype | Runtime (5 fixtures) | Cold Load | Peak MPS Driver Memory |
| :--- | ---: | ---: | ---: |
| `bfloat16` | 443.12 - 474.07 s | 7.12 s | 2,950.47 MB |
| `float16` (default) | 290.09 - 356.19 s | 6.20 s | 3,144.66 MB |

FP16 matched BF16 closely across all five fixtures (56.39-62.34 dB PSNR, 0.50-0.76 garment deltaE76, no NaN/Inf). Full per-fixture metrics, profiling breakdown, and rejected experiments are in [PROJECT_REPORT.md](PROJECT_REPORT.md#7-apple-m2-mps-optimization--acceptance-results).

## Known Limitations, Licenses, and Security

- **Limitations:** Single-worker inference takes roughly 4.8-5.9 minutes per job on 8 GB M2. Fine prints, collars, and small buttons can soften; some open-front patterned shirts render unbuttoned over an inner tee. The `hosted` provider is an unconfigured stub (`501`). Database tables initialize via `db.create_all()` (no Alembic migrations yet).
- **Non-commercial model licenses:** `fashn-human-parser` (`nvidia-segformer-noncommercial`) and optional CatVTON weights (`cc-by-nc-sa-4.0`) are **non-commercial**. FASHN VTON v1.5 and DWPose weights are `apache-2.0`; SD 1.5 inpainting is `creativeml-openrail-m`; SD VAE ft-mse is `mit`. Review upstream licenses before any commercial use.
- **Security:** `backend/.env`, `backend/instance/`, uploaded images, and model weights are gitignored. All private images are served only through JWT-authenticated routes with `X-Content-Type-Options: nosniff`. Never commit secrets.
