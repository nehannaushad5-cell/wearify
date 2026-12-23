# Wearify

AI-powered virtual clothing try-on web application built with **React**, **Flask**, **SQLAlchemy**, and **FASHN VTON v1.5** running locally on **Apple Silicon (MPS)**.

Users can register securely, upload and pose-validate body photographs, manage a private wardrobe with automatic garment segmentation, generate virtual try-on previews for **upper-body**, **lower-body**, and **dress** garments, compare results side-by-side, and review try-on history.

> For the full architecture breakdown, database schema, API reference, try-on workflow, and Apple M2 benchmark methodology, see [PROJECT_REPORT.md](PROJECT_REPORT.md).

---

## Sample Output Showcase

Below are the sample studio demo assets included in `frontend/src/assets/demo/`:

| Base Person | Garment | Try-On Preview |
| :---: | :---: | :---: |
| ![Sample profile photo](frontend/src/assets/demo/profile-photo.jpg) | ![Sample garment photo](frontend/src/assets/demo/garment-photo.jpg) | ![Sample try-on result](frontend/src/assets/demo/tryon-result.jpg) |

*(Images above are static demo showcase assets shipped with the frontend landing page.)*

### Application Screenshots (Placeholders)

Actual UI screenshots have not been captured into `docs/screenshots/` yet. Replace each placeholder below after running the app locally:

| Screen | Placeholder Path | What to Capture |
| :--- | :--- | :--- |
| Landing & Showcase | `<!-- TODO: add docs/screenshots/home.png -->` | Hero section and how-it-works overview at `/` |
| Auth & Dashboard | `<!-- TODO: add docs/screenshots/dashboard.png -->` | Account overview, photo/garment counts, and quick actions at `/dashboard` |
| Profile & Pose Validation | `<!-- TODO: add docs/screenshots/profile.png -->` | Uploaded photo grid and MediaPipe `ValidationReportCard` at `/profile` |
| Garment Wardrobe | `<!-- TODO: add docs/screenshots/garments.png -->` | Category filters, upload panel, and segmented garment previews at `/garments` |
| Try-On Studio & Compare | `<!-- TODO: add docs/screenshots/tryon-studio.png -->` | Live progress state, sticky Fitting Mirror, and compare view at `/try-on` |
| Try-On History | `<!-- TODO: add docs/screenshots/history.png -->` | Completed job cards, status filtering, and PNG download |

---

## Features

- **Authentication & Session Security**
  - User registration, login, logout, and current-user lookup via Flask-JWT-Extended (`Bearer` tokens) and Bcrypt password hashing.
  - Database-backed JWT revocation (`token_blocklist`) on logout.
  - Strict per-user isolation on all photos, garments, try-on jobs, and streamed image files.
- **Profile & Body Photo Validation**
  - Profile bio and avatar upload/removal.
  - Multi-category body photo library (`full_body_front`, `side_angled`, `upper_body`) with primary photo selection (up to `MAX_USER_PHOTOS`, default `12`).
  - Automated image checks and MediaPipe Pose Landmarker (`pose_landmarker_full.task`) validation stored as JSON reports.
- **Garment Wardrobe & Segmentation**
  - Six garment categories (`t_shirts`, `shirts`, `trousers`, `jeans`, `dresses`, `jackets`) mapped automatically to `upper_body`, `lower_body`, or `dresses` regions (up to `MAX_USER_GARMENTS`, default `24`).
  - Automatic or manual `garment_photo_type` classification (`auto`, `flat-lay`, `model`).
  - Sync or optional async (`process_async=true`) garment preprocessing producing original, thumbnail, segmented, and mask variants.
- **Virtual Try-On Studio**
  - Single-worker FIFO background job queue (`ThreadPoolExecutor(max_workers=1)`) preventing concurrent MPS memory contention, capped by `VTON_MAX_QUEUED_JOBS_PER_USER` (default `5`).
  - Automatic startup reconciliation marking leftover `queued`/`processing` jobs from prior crashes as `failed`.
  - Primary engine: **FASHN VTON v1.5** (`local_fashn`, Apache-2.0 weights) with official 20-step fast preset (`num_inference_steps=20`, `guidance_scale=1.5`, `time_shift_mu=1.5`, `skip_cfg_last_n_steps=1`, `segmentation_free=True`, `576×768`).
  - Fallback engine: **CatVTON** (`local_catvton`) preserved behind the swappable `VTONModelAdapter` interface, plus `mock` for automated tests (disabled in production) and an unconfigured `hosted` adapter stub.
  - Identity-preservation masked compositing restoring face, hair, background, unoccluded hands, and unmodified clothing while keeping generated garment interiors and boundaries intact.
  - Persisted job history, progress polling, seed tracking, runtime/memory telemetry inside `result_metadata`, and PNG download.
- **Apple Silicon MPS Optimizations**
  - Native `F.rms_norm` in MMDiT `QKNorm`, precomputed `complex64` RoPE embeddings, contiguous `v` before `SDPA`, and key-by-key streaming **`float16`** weight loading (with `FASHN_DTYPE=bfloat16` override).
  - Person segmentation reuse in identity compositing and MPS-side `torch.isfinite` checks per step.
  - Automatic MPS cache flush (`> 82%` of recommended working set) and clean abort/unload (`> 98.5%`).

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, Vite 8, React Router 7, Tailwind CSS 4, ESLint 10 |
| **Backend** | Python 3.11+, Flask 3.1+, Flask-SQLAlchemy, Flask-JWT-Extended, Flask-Bcrypt, Flask-CORS, python-dotenv |
| **Database** | SQLite (local development) / PostgreSQL-ready URI handling (production) |
| **AI / Vision** | PyTorch 2.14.1 (Apple MPS), `torchvision` 0.29.1, `einops` 0.8.2, `onnxruntime` 1.32.0, `diffusers`, `transformers`, `safetensors`, `mediapipe` 0.10.21, OpenCV (`opencv-python-headless`), Pillow 11 |
| **Models (Local)** | FASHN VTON v1.5 + DWPose ONNX, `fashn-human-parser` (SegFormer-B4), MediaPipe Pose Landmarker; optional CatVTON + SD 1.5 inpainting + SD VAE ft-mse |
| **Testing** | pytest (85 backend/AI unit & API integration tests) |

---

## Architecture

```mermaid
flowchart LR
    U["Browser (React + Vite :5173)"] -->|"REST + Bearer JWT (/api)"| API["Flask API (:5001)"]
    API --> AUTH["Auth & Ownership Services"]
    API --> DB[("SQLite / PostgreSQL")]
    API --> STORE["Private Upload Storage"]
    API --> QUEUE["Single-Worker FIFO Queue"]
    QUEUE --> REG["VTON Provider Registry"]
    REG --> FASHN["FashnVTONLocalAdapter (default, FP16 MPS)"]
    REG --> CAT["CatVTONLocalAdapter (fallback)"]
    REG --> MOCK["MockVTONAdapter (tests / dev)"]
    FASHN --> PRE["CPU: FashnHumanParser + DWPose"]
    PRE --> DIT["MPS: MMDiT 20-Step Euler Sampling"]
    DIT --> COMP["CPU: Identity Compositing"]
    COMP --> STORE
```

---

## Repository Structure

```text
wearify/
├── ai_engine/
│   ├── postprocessing/
│   │   └── identity_compositor.py    # Region-aware identity preservation compositing
│   ├── preprocessing/                # Image validation, MediaPipe pose, garment & human parsing
│   ├── tryon/
│   │   ├── checkpoints.py            # Selective checkpoint manifests & disk-space guard
│   │   ├── fashn_adapter.py          # FASHN VTON v1.5 Apple MPS adapter (default)
│   │   ├── fashn_vton/               # MMDiT, DWPose, preprocessing, Apache-2.0 LICENSE
│   │   ├── catvton_adapter.py        # CatVTON fallback adapter
│   │   └── tone_anchor.py            # Optional garment tone refinement (CatVTON path)
│   ├── checkpoints/                  # Ignored by Git (downloaded locally)
│   └── models/                       # Ignored by Git (pose_landmarker_full.task)
├── backend/
│   ├── app/
│   │   ├── __init__.py               # App factory, JWT revocation, error handlers, health check
│   │   ├── models/                   # User, TokenBlocklist, UserPhoto, Garment, TryOnJob
│   │   ├── routes/                   # auth, profile, garments, tryon blueprints
│   │   ├── services/                 # auth, profile, garment, storage, tryon, provider registry
│   │   └── utils/                    # JSON envelopes & request validators
│   ├── tests/                        # 10 pytest modules (85 tests)
│   ├── config.py                     # Env-driven config & startup secret validation
│   ├── requirements*.txt             # Staged backend, MediaPipe, CatVTON, and FASHN deps
│   ├── .env.example                  # Redacted environment variable template
│   └── run.py                        # Flask development entrypoint
├── frontend/
│   ├── src/
│   │   ├── assets/demo/              # Static sample showcase images
│   │   ├── components/               # AuthenticatedImage, Upload panels, TryOnResultPanel, etc.
│   │   ├── context/AuthContext.jsx   # JWT session state
│   │   ├── pages/                    # Home, Login, Register, Dashboard, Profile, Garments, TryOn
│   │   ├── routes/AppRouter.jsx      # Route map & ProtectedRoute guard
│   │   └── services/api.js           # API client
│   ├── package.json
│   └── vite.config.js                # Proxies /api -> http://127.0.0.1:5001
├── PROJECT_REPORT.md                 # Detailed technical report
└── README.md
```

---

## Local Setup

### Prerequisites

- macOS Apple Silicon (tested on MacBook Air M2, 8 GB unified memory, macOS 27.2.1) for `local_fashn` MPS inference.
- Python **3.11+** and Node.js **18+**.
- At least **10 GiB free disk** recommended before downloading local model weights (enforced by `ai_engine/tryon/checkpoints.py`).

### 1. Backend Environment & Dependencies

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install --no-deps -r requirements-ai.txt
pip install --no-cache-dir -r requirements-vton.txt
pip install -r requirements-fashn.txt
```

*(Installing `mediapipe==0.10.21` with `--no-deps` preserves prebuilt macOS Apple Silicon `opencv-python-headless` wheels. `requirements-vton.txt` pins `torch>=2.6.0,<2.15.0`.)*

### 2. Model Weights (Local Only, Not Committed)

Download the MediaPipe Pose Landmarker (`9.0 MB`):

```bash
mkdir -p ../ai_engine/models
curl -fsSL -o ../ai_engine/models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

Check the local checkpoint inventory for **FASHN VTON v1.5**, **DWPose**, and **`fashn-human-parser`** (see `ai_engine/tryon/checkpoints.py` for exact filenames, expected byte sizes, and repository IDs):

- `ai_engine/checkpoints/fashn-vton/`: `model.safetensors`, `dwpose/yolox_l.onnx`, `dwpose/dw-ll_ucoco_384.onnx` (`fashn-ai/fashn-vton-1.5`, Apache-2.0)
- `ai_engine/checkpoints/fashn-human-parser/`: `config.json`, `preprocessor_config.json`, `model.safetensors` (`fashn-ai/fashn-human-parser`, non-commercial license)
- Optional fallback (`local_catvton`): `catvton/`, `sd15-inpainting/`, and `sd-vae-ft-mse/` (see `CATVTON_SELECTIVE_MANIFEST` in `ai_engine/tryon/checkpoints.py`; CatVTON weights are `cc-by-nc-sa-4.0`)

### 3. Configure Environment Variables

Copy the template and generate **two distinct** 64-character hex secrets locally (never commit `backend/.env` or paste real keys into issues/chats):

```bash
cp .env.example .env
python3 -c "import secrets; print(secrets.token_hex(32))"
python3 -c "import secrets; print(secrets.token_hex(32))"
```

Key settings in `backend/.env`:

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `SECRET_KEY` | *(required)* | App refuses to start if unset |
| `JWT_SECRET_KEY` | *(required)* | Separate secret for signing Bearer JWTs |
| `DATABASE_URL` | `sqlite:///wearify_dev.db` | SQLite in dev; PostgreSQL required in production |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins |
| `VTON_PROVIDER` | `local_fashn` (`mock` in tests) | `local_fashn`, `local_catvton`, `mock`, or `hosted` (stub) |
| `VTON_DEVICE` | `mps` | Apple Silicon MPS or explicit `cpu` |
| `FASHN_DTYPE` | `float16` | Set `bfloat16` to override back to BF16 |
| `FASHN_DEFAULT_STEPS` | `20` | Official 20-step fast preset |
| `FASHN_DEFAULT_GUIDANCE_SCALE` | `1.5` | Official guidance scale |
| `FASHN_TIME_SHIFT_MU` | `1.5` | Official rectified-flow shift |
| `VTON_MAX_QUEUED_JOBS_PER_USER` | `5` | Per-user queue cap |

### 4. Start Backend & Frontend

**Terminal 1 — Flask API** (uses port `5001` to match `frontend/vite.config.js` and avoid macOS AirPlay Receiver / ControlCenter on port `5000`):

```bash
cd /path/to/wearify
MPLCONFIGDIR=/tmp PORT=5001 backend/.venv/bin/python backend/run.py
```

**Terminal 2 — Vite Dev Server**:

```bash
cd /path/to/wearify/frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

**Verify connectivity**:

```bash
curl http://127.0.0.1:5001/api/health
curl http://127.0.0.1:5173/api/health
```

Open `http://127.0.0.1:5173`.

---

## Testing & Verification

```bash
# Backend unit and API integration tests (uses isolated in-memory SQLite + mock VTON)
MPLCONFIGDIR=/tmp backend/.venv/bin/pytest backend/tests

# Frontend lint and production build
cd frontend && npm run lint && npm run build
```

Verified result: **85 passed** in `backend/tests` (`38.86 s`).

---

## Measured Local Performance (Apple M2, 8 GB RAM)

Measured sequentially with `seed=42`, `20` steps, `CFG=1.5`, `time_shift_mu=1.5`, `skip_cfg_last_n_steps=1`, `segmentation_free=True`, `576×768` on PyTorch `2.14.1`:

| Metric | Prior BF16 Baseline (`blue_tee`) | Final Paired BF16 (5 fixtures) | Final Paired FP16 (5 fixtures) |
| :--- | ---: | ---: | ---: |
| Total runtime per job | `499.47 s` | `443.12 – 474.07 s` | **`290.09 – 356.19 s`** |
| Sampling time (20 steps) | `481.65 s` | `428.07 – 465.19 s` | **`274.40 – 348.24 s`** |
| Cold load time (reused on warm jobs) | `8.34 s` | `7.12 s` | **`6.20 s`** |
| Peak MPS driver memory | `2,950.47 MB` | `2,950.47 MB` | **`3,144.66 MB`** (`57.6%` of 5.33 GB limit) |
| FP16 vs BF16 PSNR / Garment ΔE76 | — | reference | **`56.39 – 62.34 dB` / `0.50 – 0.76`** |
| Non-finite (`NaN`/`Inf`) outputs | None | None | **None** |

Runtime depends heavily on available system RAM and thermal state on an 8 GB fanless MacBook Air; closing heavy background apps before running try-on jobs helps keep inference near the lower end of the range.

---

## Known Limitations

- Local inference runs sequentially on one worker (~5–6 minutes per job in FP16 on M2 8 GB).
- Some pretrained checkpoints carry non-commercial licenses (`fashn-human-parser` and CatVTON weights). Review upstream licenses before any commercial deployment.
- Pointed collars, small buttons, and fine prints can soften slightly compared to input product photos; identity compositing leaves generated garment pixels untouched.
- `hosted` provider is a stub returning `501 hosted_provider_not_configured`.
- Database schema updates currently run via `db.create_all()` plus a minimal nullable-column compatibility helper rather than Alembic migrations.

---

## Security Notes

- Never commit `backend/.env`, `backend/instance/`, uploaded user photos, or generated try-on images (all are excluded via `.gitignore`).
- `backend/config.py` refuses to start if `SECRET_KEY` or `JWT_SECRET_KEY` is missing, and disables `mock` try-on jobs when `FLASK_ENV=production`.
- All private images are served strictly through JWT-authenticated endpoints with ownership checks and `X-Content-Type-Options: nosniff`.
