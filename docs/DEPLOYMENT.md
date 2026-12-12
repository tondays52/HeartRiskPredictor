# CardioRisk AI — Split Cloud Deployment Guide (Vercel + Railway)

CardioRisk AI deploys publicly using a two-tier cloud architecture:

1. **Vercel (Public HTTPS Frontend & Mobile QR Capture Suite)**
   - Serves `landing_page/` at `/` (`https://<your-app>.vercel.app/`)
   - Serves all mobile QR capture tools (`frontend/*.html`, `frontend/*.css`) at `/tools/*.html` with valid HTTPS (required for mobile camera/microphone/IMU permissions)
   - Rewrites backend REST endpoints (`/analyze-*`, `/predict*`, `/api/*`, `/login`, `/register`, `/health`, etc.) to the Railway FastAPI service
   - Redirects `/portal` to the Railway Streamlit Dashboard service

2. **Railway (Persistent ML Compute + Dashboard + Managed PostgreSQL)**
   - **Postgres**: Managed PostgreSQL database (`DATABASE_URL`)
   - **`api` service** (`APP_SERVICE=api`): Runs `uvicorn backend.app:app` with TensorFlow/Keras, XGBoost, SHAP, librosa, and ReportLab
   - **`dashboard` service** (`APP_SERVICE=dashboard`): Runs `streamlit run frontend/app.py`

## Environment Variables

### `api` Service (Railway)
| Variable | Value / Description |
| :--- | :--- |
| `APP_SERVICE` | `api` |
| `DATABASE_URL` | `${{Postgres.DATABASE_URL}}` (automatic PostgreSQL connection; falls back to SQLite locally if unset) |
| `SECRET_KEY` | High-entropy random secret for HMAC/JWT session signing |
| `PUBLIC_WS_URL` | `wss://<api-domain>.up.railway.app` (used by `/api/runtime-config` so `live_telemetry.html` opens direct WSS connections) |
| `PUBLIC_MOBILE_URL` | `https://<your-app>.vercel.app` (used for mobile capture links) |
| `GEMINI_API_KEY` | Optional Gemini API key for live conversational AI triage in `/api/chat` |

### `dashboard` Service (Railway)
| Variable | Value / Description |
| :--- | :--- |
| `APP_SERVICE` | `dashboard` |
| `DATABASE_URL` | `${{Postgres.DATABASE_URL}}` |
| `SECRET_KEY` | Same random secret as the `api` service |
| `BACKEND_URL` | `https://<api-domain>.up.railway.app` |
| `PUBLIC_MOBILE_URL` | `https://<your-app>.vercel.app` (rewrites QR code destinations to HTTPS Vercel `/tools/...`) |
