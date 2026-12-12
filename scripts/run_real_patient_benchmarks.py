"""
CardioRisk AI - Real Held-Out Patient End-to-End Benchmark Suite
Exercises the complete FastAPI diagnostic pipeline (/analyze-ecg, /analyze-heart-sound,
/analyze-scg, /analyze-retinal, /predict, /generate-pdf-report, /fhir/export-bundle)
on genuine held-out clinical test samples from PTB-XL Fold 10, CinC 2016, Kaggle X_test,
TaebiLab-MSCardio, and Fundus-AVSeg.
"""
import os
import sys
import ast
import glob
import wave
import base64
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "Datasets", "dataset"))
sys.path.insert(0, PROJECT_ROOT)

from backend.app import app

client = TestClient(app)


def read_wfdb_fmt16(rec_path: str) -> np.ndarray:
    with open(rec_path + ".hea", "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    n_sig = int(lines[0].split()[1])
    gains, baselines = [], []
    for i in range(1, 1 + n_sig):
        parts = lines[i].split()
        g_str = parts[2].split("/")[0].split("(")[0]
        g_val = float(g_str) if g_str else 1000.0
        gains.append(g_val if g_val != 0 else 1000.0)
        baselines.append(int(parts[4]) if len(parts) > 4 else 0)
    raw = np.fromfile(rec_path + ".dat", dtype="<i2").reshape(-1, n_sig).astype(np.float32)
    return (raw - np.array(baselines, dtype=np.float32)) / np.array(gains, dtype=np.float32)


def main():
    print("=" * 76)
    print("  CARDIORISK AI - REAL HELD-OUT PATIENT END-TO-END SYSTEM BENCHMARK")
    print("=" * 76)

    # Load held-out clinical tabular records
    Xt = pd.read_parquet(os.path.join(PROJECT_ROOT, "data", "processed", "X_test.parquet"))
    yt = pd.read_parquet(os.path.join(PROJECT_ROOT, "data", "processed", "y_test.parquet")).values.ravel()
    pos_idx = np.where(yt == 1)[0][:10]
    neg_idx = np.where(yt == 0)[0][:10]

    # Load PTB-XL Fold 10 normal & abnormal ECGs
    ptb_dir = os.path.join(DS_DIR, "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
    ptb_df = pd.read_csv(os.path.join(ptb_dir, "ptbxl_database.csv"))
    scp_df = pd.read_csv(os.path.join(ptb_dir, "scp_statements.csv"), index_col=0)
    diag_classes = set(scp_df[scp_df["diagnostic"] == 1.0].index.tolist())
    fold10 = ptb_df[ptb_df["strat_fold"] == 10].copy()
    fold10["y"] = fold10["scp_codes"].apply(
        lambda s: 0 if ("NORM" in ast.literal_eval(s) and not [k for k in ast.literal_eval(s) if k in diag_classes and k != "NORM"]) else 1
    )
    ecg_pos = fold10[fold10["y"] == 1].head(10)["filename_lr"].tolist()
    ecg_neg = fold10[fold10["y"] == 0].head(10)["filename_lr"].tolist()

    # Load CinC 2016 normal & abnormal WAVs
    hs_pos, hs_neg = [], []
    for sub in ["training-a", "training-b", "training-c", "training-d", "training-e", "training-f"]:
        ref = os.path.join(DS_DIR, "cinic2016", sub, "REFERENCE.csv")
        if os.path.exists(ref):
            rdf = pd.read_csv(ref, header=None, names=["rec", "lbl"])
            for _, r in rdf[rdf["lbl"] == 1].head(2).iterrows():
                wp = os.path.join(DS_DIR, "cinic2016", sub, f"{r['rec']}.wav")
                if os.path.exists(wp):
                    hs_pos.append(wp)
            for _, r in rdf[rdf["lbl"] == -1].head(2).iterrows():
                wp = os.path.join(DS_DIR, "cinic2016", sub, f"{r['rec']}.wav")
                if os.path.exists(wp):
                    hs_neg.append(wp)

    # Load sample SCG & Fundus test files
    scg_files = sorted(glob.glob(os.path.join(DS_DIR, "TaebiLab-MSCardio-7e5414e", "MSCardio", "Subject_*", "Recording_*", "scg.csv")))
    avseg_dir = os.path.join(DS_DIR, "Fundus-AVSeg", "Fundus-AVSeg")
    ret_files = [os.path.join(avseg_dir, "images", ln.strip()) for ln in open(os.path.join(avseg_dir, "testing.txt")) if ln.strip()]

    rows_out = []
    # Run 20 real paired patient profiles (10 positive CVD, 10 negative CVD)
    for k in range(20):
        is_pos = k < 10
        i_tab = int(pos_idx[k] if is_pos else neg_idx[k - 10])
        row_t = Xt.iloc[i_tab]
        true_lbl = int(yt[i_tab])

        # 1. Analyze real ECG from Fold 10
        ecg_rel = ecg_pos[k % len(ecg_pos)] if is_pos else ecg_neg[(k - 10) % len(ecg_neg)]
        ecg_sig = read_wfdb_fmt16(os.path.join(ptb_dir, ecg_rel))
        r_ecg = client.post("/analyze-ecg", json={"waveform": ecg_sig.tolist(), "sample_rate": 100})
        assert r_ecg.status_code == 200, f"ECG failed: {r_ecg.text}"
        ecg_json = r_ecg.json()
        ecg_feats = dict(ecg_json["features"])
        ecg_feats["neural_risk_probability"] = ecg_json["ecg_risk_probability"]

        # 2. Analyze real Heart Sound from CinC 2016
        hs_wp = hs_pos[k % len(hs_pos)] if is_pos else hs_neg[(k - 10) % len(hs_neg)]
        with open(hs_wp, "rb") as f:
            b64_wav = base64.b64encode(f.read()).decode("ascii")
        r_hs = client.post("/analyze-heart-sound", json={"audio_base64": b64_wav, "audio_format": "wav"})
        assert r_hs.status_code == 200, f"HS failed: {r_hs.text}"
        hs_json = r_hs.json()
        hs_feats = dict(hs_json["features"])
        hs_feats["neural_risk_probability"] = hs_json["heart_sound_risk_probability"]

        # 3. Analyze real SCG & Retinal for full 5+ modality fusion on first 6 cases
        scg_feats = None
        ret_feats = None
        if k < 6 and scg_files and ret_files:
            df_scg = pd.read_csv(scg_files[k % len(scg_files)])[["x", "y", "z"]].head(600).values
            r_scg = client.post("/analyze-scg", json={"waveform": df_scg.tolist(), "sample_rate": 100})
            if r_scg.status_code == 200:
                sj = r_scg.json()
                scg_feats = dict(sj["features"])
                scg_feats["neural_risk_probability"] = sj["scg_risk_probability"]

            with open(ret_files[k % len(ret_files)], "rb") as f:
                b64_ret = base64.b64encode(f.read()).decode("ascii")
            r_ret = client.post("/analyze-retinal", json={"image_base64": b64_ret})
            if r_ret.status_code == 200:
                rj = r_ret.json()
                ret_feats = dict(rj["features"])
                ret_feats["neural_risk_probability"] = rj["retinal_risk"]

        # 4. Run full multimodal /predict
        payload = {
            "age": int(np.clip(row_t["age"], 18, 100)),
            "gender": int(np.clip(row_t["gender"], 1, 2)),
            "height_cm": float(np.clip(row_t["height_cm"], 100, 220)),
            "weight_kg": float(np.clip(row_t["weight_kg"], 30, 200)),
            "systolic_bp": int(np.clip(row_t["systolic_bp"], 70, 240)),
            "diastolic_bp": int(np.clip(row_t["diastolic_bp"], 40, 140)),
            "cholesterol": int(np.clip(row_t["cholesterol"], 1, 3)),
            "glucose": int(np.clip(row_t["glucose"], 1, 3)),
            "smoking": int(row_t["smoking"]),
            "alcohol": int(row_t["alcohol"]),
            "physical_activity": int(row_t["physical_activity"]),
            "ecg": ecg_feats,
            "heart_sound": hs_feats,
        }
        if scg_feats:
            payload["scg"] = scg_feats
        if ret_feats:
            payload["retinal"] = ret_feats

        r_pred = client.post("/predict", json=payload)
        assert r_pred.status_code == 200, f"Predict failed: {r_pred.text}"
        pj = r_pred.json()

        # Verify PDF + FHIR generation on sample cases
        if k in (0, 10):
            r_pdf = client.post("/generate-pdf-report", json={"patient_data": payload, "result": pj})
            assert r_pdf.status_code == 200 and len(r_pdf.content) > 1000
            r_fhir = client.post("/fhir/export-bundle", json={"patient_data": payload, "result": pj})
            assert r_fhir.status_code == 200 and r_fhir.json().get("resourceType") == "Bundle"

        rows_out.append({
            "case_id": f"REAL_{k+1:02d}",
            "true_label": true_lbl,
            "tabular_prob": round(float(pj["risk_probability"]), 4),
            "ecg_prob": round(float(ecg_json["ecg_risk_probability"]), 4),
            "hs_prob": round(float(hs_json["heart_sound_risk_probability"]), 4),
            "fused_score_pct": round(float(pj["fused_risk_score"]), 2),
            "risk_category": pj["risk_category"],
            "modalities": ",".join(pj["modalities_used"]),
        })

    df_res = pd.DataFrame(rows_out)
    out_csv = os.path.join(PROJECT_ROOT, "reports", "real_patient_test_results.csv")
    df_res.to_csv(out_csv, index=False)

    y_true = df_res["true_label"].values
    y_prob = df_res["fused_score_pct"].values / 100.0
    y_pred = (y_prob >= 0.50).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(df_res.to_string(index=False))
    print("\n--- END-TO-END MULTIMODAL COHORT SUMMARY (N=20 REAL CASES) ---")
    print(f"Accuracy : {accuracy_score(y_true, y_pred)*100:.2f}%")
    print(f"ROC-AUC  : {roc_auc_score(y_true, y_prob):.4f}")
    print(f"CM       : {cm.tolist()}")
    print(f"Saved to : {out_csv}")


if __name__ == "__main__":
    main()
