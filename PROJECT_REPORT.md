# Wearify — Technical Project Report

This report documents Wearify as implemented in the repository (`main` branch). All routes, database columns, configuration flags, dependencies, and benchmark numbers are drawn directly from the codebase and recorded local test runs.

---

## 1. Executive Summary & Scope

Wearify is a full-stack virtual try-on web application engineered to run locally at zero API cost on consumer Apple Silicon hardware (MacBook Air M2, 8 GB unified memory).

Core design goals achieved in the current implementation:
- **End-to-end user workflow:** Authentication with JWT revocation, pose-validated profile photos, categorized garment management with segmentation, async virtual try-on generation, result comparison, and job history.
- **Privacy by default:** Uploaded photos, garments, masks, and try-on outputs live outside the web root under `UPLOAD_FOLDER` and are streamed only after JWT authentication and ownership checks.
- **Pluggable inference engine:** `VTONModelAdapter` decouples Flask from model specifics, supporting `local_fashn` (default), `local_catvton` (fallback), `mock` (testing), and `hosted` (unconfigured placeholder stub).
- **Verified Apple Silicon acceleration:** Profiling-guided optimizations (`F.rms_norm`, `complex64` RoPE, contiguous `v` before `SDPA`, streaming `float16` safetensors loading, and `person_seg` reuse) reduced controlled single-job runtimes from `499.47 s` (prior BF16 baseline) to `290.09–356.19 s` (FP16 across five paired acceptance fixtures) with zero `NaN`/`Inf` outputs and `56.39–62.34 dB` PSNR vs BF16.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Client["Frontend (React 19 + Vite 8)"]
        R["AppRouter + ProtectedRoute"]
        AC["AuthContext (Bearer JWT)"]
        UI["Pages: Home, Dashboard, Profile, Garments, TryOn"]
        IMG["AuthenticatedImage (Blob Fetch)"]
    end

    subgraph Server["Backend (Flask 3.1)"]
        BP["Blueprints: auth, profile, garments, tryon"]
        SVC["Services: auth, profile, garment, image_validation, storage, tryon"]
        DB[("SQLAlchemy: SQLite (dev) / PostgreSQL (prod)")]
        FS["Private Storage: instance/uploads/<user_id>/"]
        WK["ThreadPoolExecutor (max_workers=1, FIFO)"]
    end

    subgraph AI["AI Engine (ai_engine/)"]
        REG["resolve_vton_adapter()"]
        MP["MediaPipe Pose Landmarker (CPU)"]
        HP["FashnHumanParser SegFormer-B4 (CPU)"]
        FASHN["FashnVTONLocalAdapter (MPS FP16/BF16)"]
        DW["DWPose ONNX (CPU)"]
        IC["Identity Compositor (CPU)"]
        CAT["CatVTONLocalAdapter (Fallback)"]
    end

    UI --> AC --> BP
    IMG --> BP
    BP --> SVC
    SVC --> DB
    SVC --> FS
    SVC --> MP
    SVC --> HP
    SVC --> WK --> REG
    REG --> FASHN
    REG --> CAT
    FASHN --> HP
    FASHN --> DW
    FASHN --> IC
```

### Architectural Highlights
- **Single-worker execution model:** `backend/app/services/tryon_service.py` maintains a process-local `ThreadPoolExecutor(max_workers=1, thread_name_prefix="wearify-tryon-worker")` so MPS jobs never execute concurrently on 8 GB unified memory.
- **Singleton model reuse:** `backend/app/services/tryon_providers.py` caches one local adapter instance keyed by a configuration signature (provider, checkpoint dirs, device, `FASHN_DTYPE`, `time_shift_mu`, `skip_cfg_last_n_steps`, `segmentation_free`, `enable_identity_compositing`). Changing provider or signature unloads the prior model cleanly before loading the new one.
- **Crash recovery:** `reconcile_interrupted_tryon_jobs()` runs during `create_app()` startup and transitions any leftover `queued` or `processing` jobs from a previous server process to `failed`.
- **Consistent API envelope:** All endpoints return `{"status": "success", "data": ..., "message": ...}` or `{"status": "error", "error": {"code": ..., "message": ..., "details": ...}}`.

---

## 3. Repository & Module Map

```text
wearify/
├── ai_engine/
│   ├── postprocessing/identity_compositor.py  # Region-aware identity preservation compositing
│   ├── preprocessing/                         # Validation, MediaPipe pose, garment & human parsing
│   ├── tryon/
│   │   ├── checkpoints.py                     # Selective manifests & 10 GiB disk-space guard
│   │   ├── fashn_adapter.py                   # FASHN VTON v1.5 Apple MPS adapter (default)
│   │   ├── fashn_vton/                        # MMDiT, DWPose ONNX, preprocessing, Apache-2.0 LICENSE
│   │   ├── catvton_adapter.py                 # CatVTON fallback adapter
│   │   └── tone_anchor.py                     # Optional garment colour anchoring (CatVTON path)
│   ├── checkpoints/                           # Gitignored local model weights
│   └── models/                                # Gitignored MediaPipe pose_landmarker_full.task
├── backend/
│   ├── app/                                   # Flask factory, models, routes, services, utils
│   ├── tests/                                 # 10 pytest modules (85 tests)
│   ├── config.py                              # Env-driven config & startup secret validation
│   ├── requirements*.txt                      # Staged backend, MediaPipe, CatVTON, and FASHN deps
│   ├── .env.example                           # Redacted environment variable template
│   └── run.py                                 # Flask development entrypoint
├── frontend/
│   ├── src/                                   # React 19 + Vite 8 + Tailwind CSS 4 SPA
│   ├── package.json
│   └── vite.config.js                         # Proxies /api -> http://127.0.0.1:5001
├── PROJECT_REPORT.md
└── README.md
```

| Path | Responsibility |
| :--- | :--- |
| `backend/config.py` | Environment-driven config (`development`, `testing`, `production`), secret enforcement, upload limits, and VTON/FASHN defaults. |
| `backend/app/__init__.py` | Flask app factory, CORS config, JWT revocation handlers, HTTP error handlers (`400`, `404`, `405`, `413`, `500`), `/api/health`, `db.create_all()`. |
| `backend/app/models/` | Five SQLAlchemy models (`User`, `TokenBlocklist`, `UserPhoto`, `Garment`, `TryOnJob`). |
| `backend/app/routes/` | Four blueprints: `auth`, `profile`, `garments`, `tryon`. |
| `backend/app/services/` | Business logic, image validation, private file path safety (`resolve_safe_storage_path`), provider registry, and FIFO worker. |
| `ai_engine/preprocessing/` | Image validators, MediaPipe pose estimator, person masker, human parser wrapper, garment processor, and `VTONModelAdapter` contracts. |
| `ai_engine/tryon/fashn_adapter.py` | Local FASHN v1.5 adapter with CPU preprocessing, streaming FP16 / BF16 MPS load, sequential CFG loop, safety aborts, and telemetry. |
| `ai_engine/tryon/fashn_vton/` | Vendored Apache-2.0 MMDiT model (`tryon_mmdit.py`), DWPose ONNX pipeline, preprocessing transforms, and compatibility wrappers. |
| `ai_engine/postprocessing/identity_compositor.py` | Region-aware alpha compositing preserving face, hair, background, unoccluded hands, and unmodified clothing. |
| `ai_engine/tryon/catvton_adapter.py` | Preserved CatVTON fallback adapter (SD 1.5 inpainting UNet + FP32 VAE + attention adapter). |
| `ai_engine/tryon/checkpoints.py` | Selective manifests, expected byte sizes, licenses, and 10 GiB free-disk safety check. |
| `frontend/src/` | React 19 SPA with Vite `/api` proxy targeting `http://127.0.0.1:5001`. |

### 3.1 Environment Variables (`backend/config.py`)

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `FLASK_ENV` | `development` | `development`, `testing`, or `production` |
| `FLASK_DEBUG` | `0` | Debug mode (`0` or `1`; always `False` in `production`/`testing`) |
| `PORT` | `5000` | Pass `PORT=5001` on macOS to match `frontend/vite.config.js` |
| `SECRET_KEY` | *(required)* | App refuses to start if unset (no hardcoded default) |
| `JWT_SECRET_KEY` | *(required)* | Separate secret for signing Bearer JWTs |
| `JWT_ACCESS_TOKEN_EXPIRES_HOURS` | `1` | Access token lifetime in hours |
| `DATABASE_URL` | `sqlite:///wearify_dev.db` | SQLite in dev; PostgreSQL required in `production` |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins (`production` requires explicit value) |
| `UPLOAD_FOLDER` | `instance/uploads` | Private upload storage outside static serving |
| `MAX_IMAGE_UPLOAD_BYTES` | `10485760` | 10 MB upload limit |
| `MAX_USER_PHOTOS` / `MAX_USER_GARMENTS` | `12` / `24` | Per-user library limits |
| `MIN_TRYON_IMAGE_WIDTH` / `HEIGHT` | `768` / `1024` | Minimum body photograph dimensions |
| `MIN_GARMENT_IMAGE_WIDTH` / `HEIGHT` | `512` / `512` | Minimum garment photograph dimensions |
| `MEDIAPIPE_POSE_MODEL_PATH` | `../ai_engine/models/pose_landmarker_full.task` | Path to MediaPipe pose model |
| `VTON_PROVIDER` | `local_fashn` (`mock` in `testing`) | `local_fashn`, `local_catvton`, `mock`, or `hosted` (stub) |
| `VTON_DEVICE` | `mps` | `mps` or explicit `cpu` |
| `VTON_DEFAULT_WIDTH` / `HEIGHT` | `576` / `768` | Default output resolution |
| `VTON_DEFAULT_STEPS` / `GUIDANCE_SCALE` | `28` / `3.5` | CatVTON defaults |
| `VTON_ENABLE_GARMENT_TONE_ANCHOR` | `1` | Optional colour refinement (skipped for `local_fashn`) |
| `VTON_QUERY_CHUNK_SIZE` | `512` | CatVTON attention chunk size |
| `VTON_MAX_QUEUED_JOBS_PER_USER` | `5` | Per-user FIFO queue limit |
| `FASHN_CHECKPOINTS_DIR` | `../ai_engine/checkpoints/fashn-vton` | Local FASHN v1.5 + DWPose directory |
| `FASHN_HUMAN_PARSER_DIR` | `../ai_engine/checkpoints/fashn-human-parser` | Local SegFormer-B4 human parser directory |
| `FASHN_DTYPE` | `float16` | `float16` (default) or `bfloat16` override |
| `FASHN_DEFAULT_STEPS` | `20` | Official 20-step fast preset |
| `FASHN_DEFAULT_GUIDANCE_SCALE` | `1.5` | Official guidance scale |
| `FASHN_TIME_SHIFT_MU` | `1.5` | Official rectified-flow shift |
| `FASHN_SKIP_CFG_LAST_N_STEPS` | `1` | Skip CFG on final denoising step |
| `FASHN_SEGMENTATION_FREE` | `1` | Enable segmentation-free preprocessing |
| `FASHN_ENABLE_IDENTITY_COMPOSITING` | `1` | Enable post-inference identity compositing |
| `CATVTON_CHECKPOINTS_DIR` | `../ai_engine/checkpoints` | Local CatVTON fallback root |
| `HUMAN_PARSER_PROVIDER` / `DEVICE` | `segformer_fashn` (`mediapipe` in `testing`) / `cpu` | Human parsing backend and device |
| `VTON_HOSTED_PROVIDER_NAME` / `API_URL` | `""` | Placeholder settings for unimplemented `hosted` stub |

---

## 4. Database Schema

Tables are initialized via `db.create_all()` in `create_app()`. A minimal compatibility helper (`_ensure_schema_compatibility()`) adds nullable `avatar_storage_path` and `bio` columns to existing SQLite `users` tables if absent.

```mermaid
erDiagram
    USERS ||--o{ TOKEN_BLOCKLIST : revokes
    USERS ||--o{ USER_PHOTOS : owns
    USERS ||--o{ GARMENTS : owns
    USERS ||--o{ TRYON_JOBS : submits
    USER_PHOTOS ||--o{ TRYON_JOBS : "person input (SET NULL)"
    GARMENTS ||--o{ TRYON_JOBS : "garment input (SET NULL)"

    USERS {
        int id PK
        string username
        string email UK
        string password_hash
        string profile_image_url
        string avatar_storage_path
        string bio
        datetime created_at
        datetime updated_at
    }
    TOKEN_BLOCKLIST {
        int id PK
        string jti UK
        string token_type
        int user_id FK
        datetime expires_at
        datetime created_at
    }
    USER_PHOTOS {
        string id PK "UUID"
        int user_id FK
        string storage_path
        string original_filename
        string category
        bool is_primary
        string validation_status
        json validation_report
        int width
        int height
        int file_size_bytes
        string mime_type
        json preprocessing_metadata
        datetime created_at
        datetime updated_at
    }
    GARMENTS {
        string id PK "UUID"
        int user_id FK
        string name
        string category
        string original_filename
        string storage_path
        string thumbnail_storage_path
        string segmented_storage_path
        string mask_storage_path
        int width
        int height
        int file_size_bytes
        string mime_type
        string validation_status
        json validation_report
        json segmentation_metadata
        string processing_status
        string processing_error
        datetime created_at
        datetime updated_at
    }
    TRYON_JOBS {
        string id PK "UUID"
        int user_id FK
        string user_photo_id FK "nullable"
        string garment_id FK "nullable"
        string provider
        string model_name
        string tryon_region
        string status
        int progress
        string status_message
        string output_storage_path
        string mask_storage_path
        int width
        int height
        int num_inference_steps
        float guidance_scale
        int seed
        float inference_time_ms
        json result_metadata
        string error_code
        string error_message
        datetime created_at
        datetime started_at
        datetime completed_at
        datetime updated_at
    }
```

### Schema Notes
- **Public serialization:** `to_dict()` on every model omits internal filesystem paths (`storage_path`, `output_storage_path`, etc.) and `password_hash`, returning authenticated API URLs instead (e.g., `/api/tryon/<id>/result`).
- **Cascade behavior:** Deleting a `User` cascades to their photos, garments, jobs, and revoked tokens. Deleting a `UserPhoto` or `Garment` sets `user_photo_id` / `garment_id` on historical `TryOnJob` rows to `NULL` rather than destroying try-on history.
- **Valid enums:**
  - `user_photos.category`: `full_body_front`, `side_angled`, `upper_body`
  - `garments.category`: `t_shirts`, `shirts`, `trousers`, `jeans`, `dresses`, `jackets` (mapped to `upper_body`, `lower_body`, `dresses`)
  - `tryon_jobs.provider`: `mock`, `local_fashn`, `local_catvton`, `hosted`
  - `tryon_jobs.status`: `queued`, `processing`, `completed`, `failed`
  - `tryon_jobs.tryon_region`: `upper_body`, `lower_body`, `dresses`

---

## 5. REST API Reference

All endpoints except `/api/health`, `/api/auth/register`, and `/api/auth/login` require `Authorization: Bearer <access_token>`.

### Health & Authentication

| Method | Path | Auth | Status | Description |
| :--- | :--- | :---: | :---: | :--- |
| `GET` | `/api/health` | No | `200` | Returns service name and active environment. |
| `POST` | `/api/auth/register` | No | `201` | Validates `username`, `email`, `password`; creates user; returns user + Bearer JWT. |
| `POST` | `/api/auth/login` | No | `200` | Verifies Bcrypt hash; returns user + Bearer JWT. |
| `POST` | `/api/auth/logout` | Yes | `200` | Persists token `jti` in `token_blocklist` to revoke the JWT immediately. |
| `GET` | `/api/auth/me` | Yes | `200` | Returns the authenticated user's public profile. |

### Profile & Body Photos (`/api/profile`)

| Method | Path | Auth | Status | Description |
| :--- | :--- | :---: | :---: | :--- |
| `GET` | `/api/profile` | Yes | `200` | Returns user info and `photo_summary`. |
| `PATCH` / `PUT` | `/api/profile` | Yes | `200` | Updates editable profile fields (e.g., `username`, `bio`). |
| `POST` | `/api/profile/avatar` | Yes | `200` | Uploads avatar (`image` or `avatar` multipart field) with validation report. |
| `GET` | `/api/profile/avatar/file` | Yes | `200` | Streams private avatar (`Cache-Control: private, no-store`, `nosniff`). |
| `DELETE` | `/api/profile/avatar` | Yes | `200` | Removes user avatar. |
| `GET` | `/api/profile/photos` | Yes | `200` | Lists owned body photos (optional `?category=` filter) + `photo_summary`. |
| `POST` | `/api/profile/photos` | Yes | `201` | Uploads body photo (`image`/`photo`, `category`, optional `set_as_primary`); runs image + MediaPipe pose checks. |
| `GET` | `/api/profile/photos/<photo_id>/file` | Yes | `200` | Streams private body photo (`Cache-Control: private, max-age=300`, `nosniff`). |
| `PATCH` | `/api/profile/photos/<photo_id>/primary` | Yes | `200` | Marks a photo as the primary full-body photograph. |
| `DELETE` | `/api/profile/photos/<photo_id>` | Yes | `200` | Deletes photo record and backing file. |

### Garments (`/api/garments`)

| Method | Path | Auth | Status | Description |
| :--- | :--- | :---: | :---: | :--- |
| `GET` | `/api/garments` | Yes | `200` | Lists owned garments (optional `?category=` filter) + `garment_summary`. |
| `POST` | `/api/garments` | Yes | `201` / `202` | Uploads garment (`image`/`garment`, `category`, `name`, optional `garment_photo_type`, optional `process_async=true`). |
| `GET` | `/api/garments/<garment_id>` | Yes | `200` | Returns garment metadata and variant URLs. |
| `DELETE` | `/api/garments/<garment_id>` | Yes | `200` | Deletes garment record and stored variants. |
| `GET` | `/api/garments/<garment_id>/file` | Yes | `200` | Streams garment file (supports `?variant=original\|thumbnail\|segmented\|mask`). |
| `GET` | `/api/garments/<garment_id>/thumbnail` | Yes | `200` | Streams garment thumbnail. |
| `GET` | `/api/garments/<garment_id>/segmented` | Yes | `200` | Streams segmented garment image. |
| `GET` | `/api/garments/<garment_id>/mask` | Yes | `200` | Streams garment binary mask. |

### Virtual Try-On (`/api/tryon`)

| Method | Path | Auth | Status | Description |
| :--- | :--- | :---: | :---: | :--- |
| `POST` | `/api/tryon` | Yes | `202` | Validates inputs and queues an async try-on job in the FIFO worker. |
| `GET` | `/api/tryon/history` | Yes | `200` | Lists try-on jobs (optional `?status=`, `?limit=1..50`, default `20`) + `summary` including `provider_defaults`. |
| `GET` | `/api/tryon/<job_id>` | Yes | `200` | Returns job status, `progress` (`0..100`), `status_message`, metadata, and `result_url` when complete. |
| `GET` | `/api/tryon/<job_id>/result` | Yes | `200` | Streams generated PNG (`Cache-Control: private, max-age=300`, `nosniff`). |
| `DELETE` | `/api/tryon/<job_id>` | Yes | `200` | Deletes try-on job record and output files. |

### `POST /api/tryon` Validation Rules
- Required: `photo_id`, `garment_id` (both verified owned by caller and present on disk).
- Optional: `provider` (defaults to `VTON_PROVIDER`), `tryon_region` (`upper_body` | `lower_body` | `dresses`), `garment_photo_type` (`auto` | `flat-lay` | `model`), `width` / `height` (even multiples of 8, `256..max`), `num_inference_steps` (`1..60`; defaults to `20` for `local_fashn`, `28` for `local_catvton`), `guidance_scale` (`1.0..15.0`; defaults to `1.5` for `local_fashn`, `3.5` for `local_catvton`), `seed` (`0..2147483647` or `null`).
- Queue protection: returns `429` once a user reaches `VTON_MAX_QUEUED_JOBS_PER_USER` (`5`).
- `provider: "mock"` returns `400 mock_disabled_in_production` when `FLASK_ENV=production`.
- `provider: "hosted"` returns `501 hosted_provider_not_configured`.

---

## 6. Virtual Try-On Workflow

```mermaid
sequenceDiagram
    participant FE as React TryOnPage
    participant API as Flask /api/tryon
    participant W as Single-Worker FIFO
    participant FA as FashnVTONLocalAdapter
    participant DB as SQLAlchemy + Disk

    FE->>API: POST /api/tryon (photo_id, garment_id, options)
    API->>DB: Validate ownership & queue cap; insert TryOnJob (queued)
    API-->>FE: 202 Accepted (job snapshot)
    W->>DB: Mark job processing
    W->>FA: generate(request, progress_callback)
    FA->>FA: CPU: FashnHumanParser (person + garment photo type)
    FA->>FA: CPU: DWPose ONNX keypoints + clothing-agnostic canvas
    FA->>FA: Load/reuse TryOnModel (MPS streaming FP16 or BF16)
    loop 20 Rectified-Flow Euler Steps (mu=1.5, CFG=1.5, skip_last=1)
        FA->>FA: Sequential v_c / v_u passes + per-step sync + MPS isfinite
        FA-->>W: progress_callback(step, 20)
    end
    FA->>FA: CPU: Identity compositing (reusing person_seg)
    FA-->>W: PNG bytes + timing & memory telemetry
    W->>DB: Save PNG privately; store result_metadata; mark completed
    FE->>API: Poll GET /api/tryon/<job_id> -> fetch /result blob
```

### FASHN v1.5 Pipeline Details
1. **Garment source selection (`_resolve_garment_source_rel_path`):** For `local_fashn`, preserves alpha-channel-segmented garments when `segmentation_method == "alpha_channel_preserved"`; otherwise passes the original garment image so FASHN handles garment isolation natively.
2. **Garment photo type detection (`classify_garment_photo_type_from_seg`):** When `garment_photo_type="auto"`, inspects `FashnHumanParser` output for face/hair, limbs, feet, torso, or combined top+bottom coverage to distinguish `model` vs `flat-lay` photos.
3. **CPU preprocessing:** Runs `FashnHumanParser` and `DWposeDetector` strictly on CPU and frees CPU detector objects (`gc.collect()`) before running MMDiT sampling on MPS.
4. **Model initialization (`FashnVTONLocalAdapter.load()`):** Uses meta-device init (`with torch.device("meta"): model = TryOnModel()`), assigns weights directly onto MPS (`strict=True, assign=True`), streams **`float16`** tensors key-by-key via `safe_open` (avoiding holding both BF16 and FP16 copies in memory), precomputes cached `complex64` RoPE embeddings via `make_cpu_pe_forward()`, and verifies every parameter/buffer matches target device and dtype.
5. **Sampling & memory guards:** Executes sequential CFG (`batch_size=1`) with `torch.mps.synchronize()` per step, checks `torch.mps.driver_allocated_memory()` against `82%` (cache flush) and `98.5%` (abort + unload) of `recommended_max_memory()`, and verifies `torch.isfinite(images).all().item()` directly on MPS.
6. **Identity compositing (`apply_identity_preservation`):** Restores original face, hair, background, unoccluded hands, and unmodified clothing (e.g., pants during `upper_body` try-on) with feathered boundaries while enforcing zero edits inside generated garment interiors/boundaries. Reuses `person_seg` directly (`exact`) or via `cv2.INTER_NEAREST` (`nearest_resized`) to avoid a duplicate CPU segmentation pass.
7. **Telemetry persistence:** Writes `model_load_time_ms`, `peak_memory_mb`, `mps_allocated_mb`, `mps_driver_peak_mb`, `model_reused`, `preproc_ms`, `sampling_ms`, `identity_compositing` metrics, and `device` into `tryon_jobs.result_metadata`.
8. **Fallback:** Setting `VTON_PROVIDER=local_catvton` routes jobs through `CatVTONLocalAdapter` (with optional `tone_anchor.py` colour refinement, skipped automatically for `local_fashn`).

---

## 7. Apple M2 MPS Optimization & Acceptance Results

All benchmarks were executed sequentially on a **MacBook Air M2 (8 GB unified RAM, PyTorch `2.14.1`, macOS `27.2.1`)** using `seed=42`, `20` steps, `CFG=1.5`, `time_shift_mu=1.5`, `skip_cfg_last_n_steps=1`, `segmentation_free=True`, and `576×768`.

### 7.1 Sublayer Profiling (`L=6912`, `H=10`, `D=128`, BF16)

| Sublayer | Measured (BF16) | Share | Action Taken |
| :--- | ---: | ---: | :--- |
| `SDPA` (`L=6912`) | `204.22 ms` | 45.9% | Already fused (`+0.23 MB` driver); `133.44 ms` in FP16 (**1.54×**). Ensured `v.contiguous()` (`-3 to -4 ms/block`). |
| `linear1` (`qkv + mlp`) | `112.66 ms` | 25.3% | `64.06 ms` in FP16 (**1.78×**). |
| `cat + linear2` | `83.64 ms` | 18.8% | `47.92 ms` in FP16 (**1.72×**). |
| `QKNorm` (custom FP32 `RMSNorm`) | `21.50 ms` | 4.8% | Switched to `F.rms_norm`: **`1.09 ms` (19.7× faster)**. |
| `apply_rope` (FP32 `2×2` matmul) | `19.26 ms` | 4.3% | Switched to preconverted `complex64` RoPE: **`5.16–5.27 ms` (3.6× faster)** (`2.38e-7` max FP32 diff). |

### 7.2 Experiments Rejected (Not Retained)
- **Conditioning embedding cache:** Paired ABAB microbenchmark showed `0.00 s` real speedup (`-34.5 ms/step` noise) while keeping `+34.60 MB` resident on MPS — reverted.
- **Periodic MPS sync (every 4 steps):** Introduced async queue back-pressure, `+207.94 MB` peak RSS, and `+17.67 s` sampling slowdown — reverted to per-step `torch.mps.synchronize()`.
- **PyTorch `2.16.0` (isolated venv):** `sdpa` was `+1.4%` slower (BF16) and `+1.7%` slower (FP16), and the full microbenchmark stalled >300 s — kept `torch 2.14.1`.
- **Batched CFG (`B=2`, FP16):** Only `+1.0%` faster (`14.07 s` vs `14.21 s`) while increasing MPS driver peak by **`+1,024 MB`** (`3,144.66 -> 4,168.66 MB`) — rejected for 8 GB M2 safety.
- **`linear2` weight splitting:** Duplicated weights added `+328 MB` memory; non-copying view slicing saved only `0.8%` — skipped.

### 7.3 Paired BF16 vs FP16 Acceptance Matrix (5 Fixtures, Unpatched Adapter)

| Fixture | Region / Type | BF16 Total | FP16 Total | Speedup (Saved) | PSNR | Garment ΔE76 (p95) | Max Diff (`>5%`) | Face / Hair / BG MAE | NaN/Inf |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `lower_pleated_trousers` | `lower_body` / `model` | `443.12 s` | **`290.09 s`** | `1.528×` (`-153.03 s`) | `60.20 dB` | `0.66` (`1.47`) | `6.0` (`0.000%`) | `0.003 / 0.001 / 0.004` | None |
| `dress_silk_dark` | `dresses` / `model` | `466.37 s` | **`351.41 s`** | `1.327×` (`-114.96 s`) | `59.34 dB` | `0.65` (`2.24`) | `13.0` (`0.007%`) | `0.005 / 0.002 / 0.006` | None |
| `upper_white_poplin_model` | `upper_body` / `model` | `453.10 s` | **`310.90 s`** | `1.457×` (`-142.20 s`) | `60.30 dB` | `0.50` (`1.41`) | `7.0` (`0.005%`) | `0.005 / 0.005 / 0.002` | None |
| `upper_patterned_floral_stripe` | `upper_body` / `flat-lay` | `450.80 s` | **`331.20 s`** | `1.361×` (`-119.60 s`) | `56.39 dB` | `0.76` (`1.62`) | `38.0` (`0.111%`) | `0.004 / 0.004 / 0.002` | None |
| `upper_black_tee` | `upper_body` / `flat-lay` | `474.07 s` | **`356.19 s`** | `1.331×` (`-117.87 s`) | `62.34 dB` | `0.51` (`2.27`) | `22.0` (`0.012%`) | `0.004 / 0.003 / 0.002` | None |
| **5-Fixture Total** | — | **`2,287.46 s`** | **`1,639.79 s`** | **`1.395×`** (`-647.67 s`) | `56.4–62.3 dB` | `0.50–0.76` | — | `≤ 0.006` | **None** |

Additional measured telemetry:
- **Peak MPS driver memory (flat across all 5 runs):** `2,950.47 MB` (BF16) vs `3,144.66 MB` (FP16, `57.6%` of 5.33 GB working set).
- **Peak RSS:** `1,498.84 MB` (BF16) vs `1,227.19 MB` (FP16).
- **Cold model load:** `7,118.14 ms` (BF16) vs `6,198.18 ms` (FP16); `0.0 ms` on warm reuse (jobs 2–5).
- **Auto `garment_photo_type` detection:** Identical across BF16 and FP16 on all 5 fixtures.
- **Additional earlier `blue_tee` validation:** Prior unmodified BF16 baseline `499.47 s` (`481.65 s` sampling) vs FP16 + fast ops `322.40 s` (`314.05 s` sampling, `PSNR = 54.84 dB` whole / `56.46 dB` isolated from 1-px `nearest_resized` mask shift, `ΔE76 = 0.51`).
- Based on 6/6 passing fixtures (including lower-body, dress, model-worn, white, dark, and patterned garments), `FASHN_DTYPE` default was switched to `float16` while keeping `FASHN_DTYPE=bfloat16` supported via environment override.

---

## 8. Security & Privacy Controls

- **Fail-fast secret validation:** `backend/config.py` refuses to start if `SECRET_KEY` or `JWT_SECRET_KEY` is missing; no hardcoded secrets exist.
- **Password & token security:** Bcrypt hashing; JWT `Bearer` tokens (1-hour default expiry); immediate revocation via `token_blocklist` on logout.
- **Authorization & isolation:** Every profile, photo, garment, and try-on route resolves ownership against the authenticated `user_id`.
- **Safe file handling:** `storage_service.resolve_safe_storage_path()` prevents path traversal; private files reside outside static serving and return `Cache-Control: private` plus `X-Content-Type-Options: nosniff`.
- **Upload validation:** Enforces `MAX_IMAGE_UPLOAD_BYTES` (`10 MB`), allowed extensions (`jpg`, `jpeg`, `png`, `webp`), minimum image dimensions (`768×1024` person, `512×512` garment), and per-user counts (`12` photos, `24` garments).
- **CORS:** Explicitly restricted to `CORS_ORIGINS` (`supports_credentials=False`).
- **Production guardrails:** Disables `mock` try-on jobs in `production` mode and requires PostgreSQL `DATABASE_URL`.
- **Git hygiene:** `.gitignore` excludes `.env`, `backend/instance/`, uploaded media, model weights, `.venv/`, and `node_modules/`.

---

## 9. Frontend Structure

Client-side routes in `frontend/src/routes/AppRouter.jsx`:

| Route | Component | Access | Purpose |
| :--- | :--- | :---: | :--- |
| `/` | `HomePage` | Public | Landing showcase with hero, features, and workflow overview |
| `/login` | `LoginPage` | Public | Email/password login |
| `/register` | `RegisterPage` | Public | Account creation |
| `/dashboard` | `DashboardPage` | Protected | Overview counts and navigation |
| `/profile` | `ProfilePage` | Protected | Profile details, avatar, body photo uploads & pose validation reports |
| `/garments` | `GarmentsPage` | Protected | Garment upload, category filter, segmentation previews |
| `/try-on` | `TryOnPage` | Protected | Try-on configuration, progress polling, sticky Fitting Mirror, Compare view, history & PNG download |
| `/privacy`, `/terms` | `PlaceholderPage` | Public | Informational policy pages |
| `*` | `NotFoundPage` | Public | 404 fallback |

All private image previews load through `AuthenticatedImage.jsx`, which fetches protected `/api/...` routes with the `Bearer` JWT header and renders object URLs so tokens are never placed in query strings.

---

## 10. Testing, Licensing & Known Limitations

### Automated Test Suite (`85 passed`)
Located under `backend/tests/` (uses isolated in-memory SQLite and mock VTON provider):
- `test_auth.py` — registration, login, logout/revocation, `/me`, error cases
- `test_profile.py` — profile update, avatar CRUD, photo upload/validation/primary/delete, isolation
- `test_garments.py` — garment upload, validation, segmentation variants, async processing, isolation
- `test_tryon.py` — job queueing, FIFO worker, history, deletion, isolation, error handling
- `test_fashn_vton.py` — RoPE/RMSNorm equivalence, dtype resolution/override, `person_seg` reuse, warm model reuse, telemetry, config defaults
- `test_human_parser.py`, `test_pose_estimator.py`, `test_tone_anchor.py`, `test_vton_phase4a.py`, `test_vton_phase4b.py` — preprocessing, checkpoint safety, adapter contracts, and colour anchoring

### Selective Checkpoint Manifest (`ai_engine/tryon/checkpoints.py`)

| Component | Upstream Repo | Size (bytes) | License | Role |
| :--- | :--- | ---: | :--- | :--- |
| FASHN VTON v1.5 weights | `fashn-ai/fashn-vton-1.5` | `1,943,668,048` | `apache-2.0` | Primary try-on MMDiT |
| DWPose YOLOX-L ONNX | `fashn-ai/fashn-vton-1.5` | `216,746,733` | `apache-2.0` | Human detection |
| DWPose wholebody ONNX | `fashn-ai/fashn-vton-1.5` | `134,399,116` | `apache-2.0` | Pose keypoints |
| `fashn-human-parser` | `fashn-ai/fashn-human-parser` | `256,146,352` | `nvidia-segformer-noncommercial` | 18-class parsing |
| CatVTON attention *(optional fallback)* | `zhengchong/CatVTON` | `198,303,368` | `cc-by-nc-sa-4.0` | Fallback attention weights |
| SD 1.5 inpainting UNet *(optional fallback)* | `stable-diffusion-v1-5/stable-diffusion-inpainting` | `1,719,154,104` | `creativeml-openrail-m` | Fallback UNet |
| SD VAE ft-mse *(optional fallback)* | `stabilityai/sd-vae-ft-mse` | `334,643,276` | `mit` | Fallback FP32 VAE |

### Known Limitations & Potential Next Steps *(Not Implemented)*
- **Inference latency:** ~4.8–5.9 minutes per try-on on 8 GB Apple M2 FP16; faster interactive speeds would require a remote GPU (`hosted` provider implementation) or a different model/quantization strategy.
- **Model traits:** Fine prints, small buttons, and pointed collars can soften slightly; some open-front patterned shirts may render unbuttoned over an existing inner tee (observed identically in both BF16 and FP16).
- **Schema migrations:** Add Alembic/Flask-Migrate before multi-user production deployment.
- **Rate limiting & cleanup:** Add request rate limiting and automated periodic purging of expired `token_blocklist` rows for production hosting.
- **UI screenshots:** Live application screenshots have not been captured into the repository yet.
