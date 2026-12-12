# CardioRisk AI — Session Work & Chat Summary (2026-12-07)

## 1. End-to-End Platform & Integration Fixes
- **Backend & Credentials ([HRP/backend/app.py](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/backend/app.py), [HRP/backend/auth.py](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/backend/auth.py))**:
  - Wired `load_dotenv()` + `GEMINI_API_KEY` (`gemini-3.5-flash-lite`) for `/api/chat`.
  - Upgraded password hashing to `bcrypt` and restricted CORS origins via `ALLOWED_ORIGINS`.
  - Converted `/ws/telemetry` to live-sensor-first (`WAITING_FOR_SENSOR` default, `?mode=sim` opt-in).
  - Re-saved all 5 `scikit-learn` `.pkl`/`.joblib` artifacts under `scikit-learn 1.5.2` with `max_diff <= 2.22e-16`.
  - Added `neural_risk_probability` pass-through across `HRVData`, `ECGData`, `HeartSoundData`, `SCGData`, and `RetinalData`, plus per-lead z-score normalization in `predict_ecg_neural` and dB-to-`[0,1]` scaling in `predict_heart_sound_neural`.
- **Windows Launchers ([HRP/start_app.bat](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/start_app.bat), [HRP/start_app.ps1](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/start_app.ps1), [HRP/run_services.ps1](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/run_services.ps1))**:
  - Added dual-port FastAPI launch (`8000` HTTP + `8443` HTTPS using `certs/cert.pem` & `certs/key.pem` for mobile camera/mic/IMU permissions) alongside Streamlit on `8501`.
  - Fixed `cmd.exe` batch parsing failure in `start_app.bat` (`... was unexpected at this time.`) by replacing `if (...)` parenthesized blocks with `goto skip_https`.

## 2. Track A — Leakage-Free Retraining, Confusion Matrices & Real Patient Benchmark
- **Retraining & Calibration ([HRP/scripts/retrain_and_calibrate_all.py](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/scripts/retrain_and_calibrate_all.py), [HRP/scripts/train_heart_sound_cnn.py](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/scripts/train_heart_sound_cnn.py), [HRP/evaluate_scaled_system.py](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/evaluate_scaled_system.py))**:
  - Fixed inverted CinC 2016 heart-sound labels (`1` abnormal / `-1` normal) and switched to 2 kHz DSP.
  - Eliminated synthetic `np.random.beta` metrics from `evaluate_scaled_system.py` and regenerated honest held-out reports/plots in [HRP/reports/](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/reports):
    - **1. Tabular Classifier (Kaggle CVD)** (`N=13,734`, thresh `0.50`): `Acc=72.99% | AUC=0.8004 | Sens=69.06% | Spec=76.84% | F1=0.7167 | Brier=0.1814`
    - **2. 12-Lead ECG 1D-CNN (PTB-XL 100Hz Fold10)** (`N=800`, thresh `0.22`): `Acc=82.12% | AUC=0.8961 | Sens=78.47% | Spec=86.41% | F1=0.8258 | Brier=0.1512`
    - **2b. 12-Lead ECG 1D-CNN (PTB-XL 500Hz Fold10)** (`N=400`, thresh `0.47`): `Acc=72.00% | AUC=0.7929 | Sens=78.68% | Spec=65.52% | F1=0.7346 | Brier=0.2433`
    - **3. Heart Sound 2D-CNN (CinC 2016)** (`N=486`, thresh `0.43`): `Acc=86.42% | AUC=0.9470 | Sens=91.00% | Spec=85.23% | F1=0.7339 | Brier=0.0826`
    - **4. Optical PPG 1D-CNN (PPG_DATASET)** (`N=32`, thresh `0.59`): `Acc=56.25% | AUC=0.4848 | Sens=18.18% | Spec=76.19% | F1=0.2222 | Brier=0.2846`
    - **5. SCG Tri-Axial 1D-CNN (MSCardio Subject-Split)** (`N=144`, thresh `0.50`): `Acc=82.64% | AUC=0.9462 | Sens=77.38% | Spec=90.00% | F1=0.8387 | Brier=0.1581`
    - **6. Retinal U-Net (Fundus-AVSeg Pixels)** (`N=327,680` px across 20 masks, thresh `0.50`): `Acc=93.46% | AUC=0.8611 | Sens=26.05% | Spec=99.87% | Dice/F1=0.4087 | Brier=0.0631`
    - **[FUSION] Calibrated Meta-Learner (Held-Out)** (`N=360`, thresh `0.50`): `Acc=85.56% | AUC=0.9272 | Sens=83.33% | Spec=87.78% | F1=0.8523 | Brier=0.1077`
- **20-Patient End-to-End Benchmark ([HRP/scripts/run_real_patient_benchmarks.py](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/scripts/run_real_patient_benchmarks.py))**:
  - Executed 20 real paired held-out cases through `/analyze-ecg`, `/analyze-heart-sound`, `/analyze-scg`, `/analyze-retinal`, `/predict`, PDF, and FHIR exports: `90.00% Accuracy | 0.9000 ROC-AUC` ([real_patient_test_results.csv](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/reports/real_patient_test_results.csv)).

## 3. Track B — DSP & HTML Tool Browser/Accessibility Fixes
- Guarded Nyquist cutoffs and flat-signal zero-division in [HRP/scripts/scg_processing.py](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/scripts/scg_processing.py) and [HRP/scripts/ecg_processing.py](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/scripts/ecg_processing.py).
- Removed fake/random fallbacks in [ppg_capture.html](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/frontend/ppg_capture.html), [scg_capture.html](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/frontend/scg_capture.html), and [retinal_capture.html](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/frontend/retinal_capture.html).
- Extracted external CSS stylesheets ([live_telemetry.css](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/frontend/live_telemetry.css), [ppg_capture.css](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/frontend/ppg_capture.css), [retinal_capture.css](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/frontend/retinal_capture.css), [scg_capture.css](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/frontend/scg_capture.css), [voice_input.css](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/frontend/voice_input.css)) serving HTTP `200` on `/tools/*.css`.
- Added `-webkit-backdrop-filter` for Safari/iOS, reordered `-webkit-background-clip` before `background-clip`, removed `maximum-scale` / `user-scalable=no` from viewport meta tags, moved `<video playsinline>` to JS runtime properties, removed `capture="environment"` from `#fileInput`, and added accessible `<label>` / `title` / `aria-label` attributes to `<select>` controls.

## 4. Track C — Streamlit UI, Step-by-Step Windows & Offline QR Integration
- Installed `qrcode` (`HRP/requirements.txt`) so `get_qr_image_data()` in [HRP/frontend/app.py](file:///e:/Projects2026/Cardiovascular%20Risk/HRP/frontend/app.py) generates crisp offline base64 PNG QR codes locally without external API latency.
- Added `render_sensor_qr_strip()` so **Desktop Capture** + **`📱 Scan with Mobile Phone (QR Code)`** appear immediately at the top of **every** sensor/model tab (`12-Lead ECG / Telemetry`, `Heart Sound (PCG)`, `Camera PPG / HRV`, `SCG Accelerometer`, `Retinal Fundus`, plus `Voice Scribe` and `Gemini Copilot`) without needing to flip a toggle first.
- Upgraded **Command Center** with 3 tabs including **🚀 Sensor Capture & Mobile QR Hub** and **📱 Instant All-Sensor QR Wall** (simultaneous scannable QR grid over `https://<LAN_IP>:8443`), and structured **Patient Assessment** into 3 step-by-step intake windows (`Step 1 · Baseline Vitals`, `Step 2 · Lifestyle & Voice Intake`, `Step 3 · Multi-Modal Sensors & Mobile QR`).

## 5. Verification Status & Remaining Backlog
- **System Suite**: `test_all_system.py` passed `15/15` test cases and `py_compile` passed across Python files.
- **UI Verification**: Streamlit `AppTest` passed `Command Center` (3 tabs, 7 QR buttons) and `Patient Assessment` (step tabs + 5 modality tabs + 7 QR buttons + 5 fusion toggles) with zero exceptions.
- **Remaining Follow-ups**:
  - Refresh Streamlit (`R` or restart `start_app.bat`) to view the newest UI changes in browser, and test a live mobile QR scan over HTTPS `:8443` on same Wi-Fi.
  - Optional future improvements: replace placeholder `estimate_blood_pressure()` formula in `scripts/ppg_processing.py`, retrain Retinal U-Net with Dice/Focal loss (`26.05%` pixel sensitivity), retrain/replace raw Optical PPG 1D-CNN (`0.4848` AUC), and retire/archive legacy root scripts (`evaluate_models.py`, `backend/api/main.py`, `scripts/validate_ensemble.py`, `scripts/test_ensemble.py`, `check_history.py`, `create_placeholders.py`).
