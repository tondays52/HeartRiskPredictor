"""
Train and Calibrate Upgraded Channel-Invariant Optical PPG Models
across BOTH clinical cohorts (N = 346 unique subjects, ~784 segments):
  1. PPG_DATASET (N = 127 subjects, 100 Hz dual/single channel + BP/HR/Age/Sex)
  2. Guilin PPG-BP Clinical Database (N = 219 patients, 657 recordings, 1000 Hz -> 100 Hz + clinical HTN/CVD labels)

Fixes the Channel-1 training/inference parity mismatch (single-channel [ppg, ppg]
alongside dual-channel [IR, Red]) so phone camera / single-sensor PPG matches training!

Produces:
  - models/ppg_cnn_model.keras & models_scaled/ppg_cnn_scaled.keras & .tflite
  - models_scaled/ppg_feature_classifier.pkl
  - models_scaled/ppg_demo_classifier.pkl
  - models_scaled/ppg_bp_estimator.pkl
  - models_scaled/ppg_heldout_eval.npz (for Stage 7 Meta-Learner Calibration)
  - Updates models_scaled/optimal_thresholds.json ('ppg', 'ppg_demo', 'ppg_cnn_weight')
"""
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
try:
    import tf_keras as keras
except ImportError:
    from tensorflow import keras
layers = keras.layers

from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import (
    accuracy_score, roc_auc_score, recall_score, f1_score,
    confusion_matrix, brier_score_loss
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import GradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV

np.random.seed(42)
tf.keras.utils.set_random_seed(42)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "Datasets", "dataset"))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODELS_SCALED_DIR = os.path.join(PROJECT_ROOT, "models_scaled")
sys.path.insert(0, PROJECT_ROOT)

from scripts.ppg_processing import extract_ppg_trace_features, compute_arterial_stiffness


def zscore_1d(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0)
    s = float(np.std(x))
    return ((x - float(np.mean(x))) / s) if s > 1e-6 else (x - float(np.mean(x)))


def zscore_2ch(sig: np.ndarray) -> np.ndarray:
    out = np.zeros_like(sig, dtype=np.float32)
    for c in range(sig.shape[1]):
        out[:, c] = zscore_1d(sig[:, c])
    return out


def bandpass_resample_ppgbp(raw_vals: np.ndarray, fs_orig: float = 1000.0, fs_target: float = 100.0):
    """Bandpass [0.5-8.0 Hz] 1000 Hz clinical PPG, resample to 100 Hz, and wrap cleanly to 1000 steps."""
    x = np.nan_to_num(np.asarray(raw_vals, dtype=np.float64), nan=np.nanmean(raw_vals))
    x = signal.detrend(x)
    nyq = fs_orig / 2.0
    b, a = signal.butter(4, [0.5 / nyq, 8.0 / nyq], btype="band")
    filt = signal.filtfilt(b, a, x)
    n_target = max(int(round(len(filt) * (fs_target / fs_orig))), 100)
    sig_100 = signal.resample(filt, n_target)
    sig_100 = zscore_1d(sig_100)
    # Extract morphological features before tiling so spectral/gradient statistics aren't altered by seams
    ten_short = np.column_stack([sig_100, sig_100]).astype(np.float32)
    feats_27 = extract_ppg_trace_features(ten_short, fs=fs_target)
    stiff = compute_arterial_stiffness(sig_100, fps=int(fs_target)) or {}
    # Tile mirror-blended or repeat cycles cleanly to 1000 steps for 1D-CNN
    reps = int(np.ceil(1000 / len(sig_100)))
    sig_1000 = np.tile(sig_100, reps)[:1000]
    sig_1000 = zscore_1d(sig_1000)
    ten_1000 = np.column_stack([sig_1000, sig_1000]).astype(np.float32)
    return ten_1000, feats_27, stiff


def find_balanced_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_score = 0.50, -1.0
    for th in np.linspace(0.30, 0.70, 81):
        pred = (y_prob >= th).astype(int)
        sens = recall_score(y_true, pred, zero_division=0)
        spec = recall_score(1 - y_true, 1 - pred, zero_division=0)
        acc = accuracy_score(y_true, pred)
        score = 0.45 * (sens + spec) + 0.10 * acc
        if score > best_score:
            best_score = score
            best_th = float(th)
    return round(best_th, 2)


def eval_metrics(name: str, y_true: np.ndarray, y_prob: np.ndarray, thresh: float):
    pred = (y_prob >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    acc = accuracy_score(y_true, pred) * 100.0
    auc = roc_auc_score(y_true, y_prob)
    sens = tp / max(tp + fn, 1) * 100.0
    spec = tn / max(tn + fp, 1) * 100.0
    f1 = f1_score(y_true, pred, zero_division=0)
    brier = brier_score_loss(y_true, y_prob)
    print(f"  [{name}] N={len(y_true)} th={thresh:.2f} | Acc={acc:.2f}% | AUC={auc:.4f} | Sens={sens:.1f}% | Spec={spec:.1f}% | F1={f1:.4f} | Brier={brier:.4f}")
    return {"name": name, "acc": acc, "auc": auc, "sens": sens, "spec": spec, "f1": f1, "brier": brier}


def main():
    X_sig_list, X_1ch_list, X_feat_list, X_phys_list, X_bp_list, y_bp_list = [], [], [], [], [], []
    y_list, groups_list, cohort_list = [], [], []

    # ---- Cohort 1: PPG_DATASET (127 subjects, 100 Hz) ----
    ppg_dir = os.path.join(DS_DIR, "PPG_DATASET")
    inp_mat = sio.loadmat(os.path.join(ppg_dir, "input_data.mat"))["input_data"]
    out_mat = sio.loadmat(os.path.join(ppg_dir, "output_data.mat"))["output_data"]
    phys_mat = sio.loadmat(os.path.join(ppg_dir, "physiological_data.mat"))["physiological_data"]
    for i in range(inp_mat.shape[0]):
        sig = inp_mat[i, 0]
        if sig.shape[0] < 500:
            continue
        sig = sig[:1000] if sig.shape[0] >= 1000 else np.pad(sig, ((0, 1000 - sig.shape[0]), (0, 0)))
        sig_dual = zscore_2ch(sig)
        # Single-channel parity view (Red/IR duplicated) matching camera PPG!
        sig_1ch = np.column_stack([sig_dual[:, 0], sig_dual[:, 0]]).astype(np.float32)

        sbp_i, dbp_i = float(out_mat[i, 0]), float(out_mat[i, 1])
        age_i, sex_i, hr_i = float(phys_mat[i, 0]), float(phys_mat[i, 1]), float(phys_mat[i, 2])
        lbl = 1 if (sbp_i >= 130 or dbp_i >= 85) else 0

        stiff = compute_arterial_stiffness(sig_1ch[:, 0], fps=100) or {}
        si = float(stiff.get("stiffness_index", 8.0))
        ri = float(stiff.get("reflection_index", 0.6))
        pwv = float(stiff.get("pulse_wave_velocity_est", si * 1.2))

        X_sig_list.append(sig_dual)
        X_1ch_list.append(sig_1ch)
        X_feat_list.append(extract_ppg_trace_features(sig_1ch, fs=100.0))
        X_phys_list.append([age_i, sex_i, hr_i])
        X_bp_list.append([si, ri, pwv, age_i, sex_i, hr_i])
        y_bp_list.append([sbp_i, dbp_i])
        y_list.append(lbl)
        groups_list.append(f"PPGDS_{i}")
        cohort_list.append("PPG_DATASET")

    # ---- Cohort 2: Guilin PPG-BP Clinical Database (219 subjects, 657 recordings) ----
    ppgbp_dir = os.path.join(DS_DIR, "PPG-BP", "Data File")
    df_bp = pd.read_csv(os.path.join(ppgbp_dir, "PPG-BP dataset.csv"), header=1)
    subj_dir = os.path.join(ppgbp_dir, "0_subject")
    n_bp_segs = 0
    for _, row in df_bp.iterrows():
        sid = str(row["subject_ID"]).strip()
        sbp_i = float(row["Systolic Blood Pressure(mmHg)"])
        dbp_i = float(row["Diastolic Blood Pressure(mmHg)"])
        age_i = float(row["Age(year)"])
        sex_i = 1.0 if str(row["Sex(M/F)"]).strip().lower().startswith("m") else 0.0
        hr_i = float(row["Heart Rate(b/m)"])
        htn = str(row.get("Hypertension", "") or "")
        has_cvd = pd.notna(row.get("cerebral infarction")) or pd.notna(row.get("cerebrovascular disease"))
        lbl = 1 if (sbp_i >= 130 or dbp_i >= 85 or "stage" in htn.lower() or has_cvd) else 0

        for seg_idx in (1, 2, 3):
            fp = os.path.join(subj_dir, f"{sid}_{seg_idx}.txt")
            if not os.path.exists(fp):
                continue
            vals = np.loadtxt(fp, dtype=np.float64)
            if len(vals) < 1000:
                continue
            ten_1000, feats_27, stiff = bandpass_resample_ppgbp(vals, fs_orig=1000.0, fs_target=100.0)
            si = float(stiff.get("stiffness_index", 8.0))
            ri = float(stiff.get("reflection_index", 0.6))
            pwv = float(stiff.get("pulse_wave_velocity_est", si * 1.2))

            X_sig_list.append(ten_1000)
            X_1ch_list.append(ten_1000)
            X_feat_list.append(feats_27)
            X_phys_list.append([age_i, sex_i, hr_i])
            X_bp_list.append([si, ri, pwv, age_i, sex_i, hr_i])
            y_bp_list.append([sbp_i, dbp_i])
            y_list.append(lbl)
            groups_list.append(f"PPGBP_{sid}")
            cohort_list.append("PPG_BP")
            n_bp_segs += 1

    X_sig = np.asarray(X_sig_list, dtype=np.float32)
    X_1ch = np.asarray(X_1ch_list, dtype=np.float32)
    X_feat = np.asarray(X_feat_list, dtype=np.float32)
    X_phys = np.asarray(X_phys_list, dtype=np.float32)
    X_demo = np.hstack([X_feat, X_phys]).astype(np.float32)
    X_bp = np.asarray(X_bp_list, dtype=np.float64)
    y_bp = np.asarray(y_bp_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=int)
    groups = np.asarray(groups_list)
    cohorts = np.asarray(cohort_list)

    print(f"Combined Clinical PPG Dataset: segments={len(y)}, unique_subjects={len(np.unique(groups))}, PPG-BP_segs={n_bp_segs}, positives={y.sum()}/{len(y)}")

    # Subject-disjoint Split (80% Train+Val / 20% Strict Held-Out Test Subjects)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    idx_trval, idx_te = next(gss.split(X_1ch, y, groups))
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    rel_tr, rel_val = next(gss_val.split(X_1ch[idx_trval], y[idx_trval], groups[idx_trval]))
    idx_tr, idx_val = idx_trval[rel_tr], idx_trval[rel_val]

    assert set(groups[idx_trval]).isdisjoint(set(groups[idx_te]))
    assert set(groups[idx_tr]).isdisjoint(set(groups[idx_val]))
    print(f"Subject-disjoint splits: Train={len(idx_tr)} ({len(np.unique(groups[idx_tr]))} subj), Val={len(idx_val)} ({len(np.unique(groups[idx_val]))} subj), HeldOut Test={len(idx_te)} ({len(np.unique(groups[idx_te]))} subj)")

    # ---- 1. Train or Reuse Channel-Invariant 1D-CNN ----
    cnn_scaled_path = os.path.join(MODELS_SCALED_DIR, "ppg_cnn_scaled.keras")
    if "--skip-cnn" in sys.argv and os.path.exists(cnn_scaled_path):
        print(f"Reusing trained {cnn_scaled_path} (--skip-cnn)...")
        ppg_cnn = keras.models.load_model(cnn_scaled_path, compile=False)
    else:
        X_cnn_tr, y_cnn_tr = [], []
        for k in idx_tr:
            views = [X_1ch[k]]
            if not np.allclose(X_sig[k], X_1ch[k]):
                views.append(X_sig[k])
            for v in views:
                X_cnn_tr.append(v)
                y_cnn_tr.append(y[k])
                for _ in range(3):
                    noise = np.random.normal(0, 0.025, v.shape).astype(np.float32)
                    scale = np.float32(np.random.uniform(0.90, 1.10))
                    shift = np.random.randint(-35, 36)
                    X_cnn_tr.append(np.roll(v, shift, axis=0) * scale + noise)
                    y_cnn_tr.append(y[k])

        X_cnn_tr = np.asarray(X_cnn_tr, dtype=np.float32)
        y_cnn_tr = np.asarray(y_cnn_tr, dtype=int)

        ppg_inp = keras.Input(shape=(1000, 2))
        x = layers.GaussianNoise(0.02)(ppg_inp)
        x1 = layers.Conv1D(24, 15, padding="same", activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3))(x)
        x2 = layers.Conv1D(24, 7, padding="same", activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3))(x)
        x = layers.Concatenate()([x1, x2])
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(4)(x)
        x = layers.Conv1D(48, 5, padding="same", activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3))(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Conv1D(64, 5, padding="same", activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])
        x = layers.Dense(32, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3))(x)
        x = layers.Dropout(0.40)(x)
        ppg_out = layers.Dense(1, activation="sigmoid")(x)

        ppg_cnn = keras.Model(ppg_inp, ppg_out, name="PPG_Upgraded_1D_CNN")
        ppg_cnn.compile(
            optimizer=keras.optimizers.Adam(5e-4),
            loss="binary_crossentropy",
            metrics=["accuracy", keras.metrics.AUC(name="auc")],
        )
        cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_cnn_tr)
        ppg_cnn.fit(
            X_cnn_tr, y_cnn_tr,
            validation_data=(X_1ch[idx_val], y[idx_val]),
            epochs=40,
            batch_size=32,
            class_weight={0: float(cw[0]), 1: float(cw[1])},
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=8, restore_best_weights=True)],
            verbose=2,
        )
        ppg_cnn.save(os.path.join(MODELS_DIR, "ppg_cnn_model.keras"))
        ppg_cnn.save(cnn_scaled_path)
        converter = tf.lite.TFLiteConverter.from_keras_model(ppg_cnn)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_bytes = converter.convert()
        with open(os.path.join(MODELS_SCALED_DIR, "ppg_cnn_scaled.tflite"), "wb") as f:
            f.write(tflite_bytes)

    p_cnn_val = ppg_cnn.predict(X_1ch[idx_val], verbose=0).ravel()
    p_cnn_te = ppg_cnn.predict(X_1ch[idx_te], verbose=0).ravel()
    print(f"  CNN Val AUC={roc_auc_score(y[idx_val], p_cnn_val):.4f} | Test AUC={roc_auc_score(y[idx_te], p_cnn_te):.4f}")

    # ---- 2. Compare & Select Best Calibrated Feature Classifiers (GroupKFold OOF) ----
    gkf = GroupKFold(n_splits=5)

    def select_best_calibrated_clf(X_mat: np.ndarray, label: str):
        candidates = {
            "LogReg_Cal": Pipeline([("s", RobustScaler()), ("c", CalibratedClassifierCV(LogisticRegression(C=0.25, max_iter=1000, random_state=42), cv=3, method="sigmoid"))]),
            "ExtraTrees_Cal": CalibratedClassifierCV(ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=4, class_weight="balanced", random_state=42), cv=3, method="sigmoid"),
            "RF_Cal": CalibratedClassifierCV(RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=4, class_weight="balanced", random_state=42), cv=3, method="sigmoid"),
            "GBR_Cal": CalibratedClassifierCV(GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.04, subsample=0.85, random_state=42), cv=3, method="sigmoid"),
        }
        best_name, best_auc, best_pipe, best_oof = None, -1.0, None, None
        for cname, clf in candidates.items():
            oof = np.zeros(len(idx_trval), dtype=np.float64)
            for f_tr, f_va in gkf.split(X_mat[idx_trval], y[idx_trval], groups[idx_trval]):
                clf.fit(X_mat[idx_trval][f_tr], y[idx_trval][f_tr])
                oof[f_va] = clf.predict_proba(X_mat[idx_trval][f_va])[:, 1]
            auc_oof = roc_auc_score(y[idx_trval], oof)
            print(f"    [{label}] {cname:16s} 5-Fold GroupOOF AUC = {auc_oof:.4f}")
            if auc_oof > best_auc:
                best_auc, best_name, best_pipe, best_oof = auc_oof, cname, clf, oof

        # Honest out-of-sample idx_val predictions (fit strictly on idx_tr) for unbiased CNN blend/threshold tuning
        from sklearn.base import clone
        val_probe = clone(best_pipe)
        val_probe.fit(X_mat[idx_tr], y[idx_tr])
        p_val_honest = val_probe.predict_proba(X_mat[idx_val])[:, 1]

        best_pipe.fit(X_mat[idx_trval], y[idx_trval])
        print(f"  -> Selected {label}: {best_name} (OOF AUC={best_auc:.4f})")
        return best_pipe, p_val_honest

    feat_clf, p_feat_val = select_best_calibrated_clf(X_feat, "SignalOnly")
    demo_clf, p_demo_val = select_best_calibrated_clf(X_demo, "Signal+Demo")

    joblib.dump(feat_clf, os.path.join(MODELS_SCALED_DIR, "ppg_feature_classifier.pkl"))
    joblib.dump(demo_clf, os.path.join(MODELS_SCALED_DIR, "ppg_demo_classifier.pkl"))

    # Optimize CNN weight & threshold on out-of-sample Validation Split (idx_val)
    best_w_sig, best_vauc = 0.50, -1.0
    for w in (0.35, 0.50, 0.65, 0.75, 0.85, 1.0):
        auc_mix = roc_auc_score(y[idx_val], w * p_cnn_val + (1.0 - w) * p_feat_val)
        if auc_mix > best_vauc:
            best_vauc, best_w_sig = auc_mix, w

    p_mix_val = best_w_sig * p_cnn_val + (1.0 - best_w_sig) * p_feat_val
    ppg_th = find_balanced_threshold(y[idx_val], p_mix_val)

    best_w_demo, best_dauc = 0.35, -1.0
    for w in (0.20, 0.35, 0.50, 0.65):
        auc_dmix = roc_auc_score(y[idx_val], w * p_cnn_val + (1.0 - w) * p_demo_val)
        if auc_dmix > best_dauc:
            best_dauc, best_w_demo = auc_dmix, w
    p_demo_mix_val = best_w_demo * p_cnn_val + (1.0 - best_w_demo) * p_demo_val
    ppg_demo_th = find_balanced_threshold(y[idx_val], p_demo_mix_val)

    p_feat_te = feat_clf.predict_proba(X_feat[idx_te])[:, 1]
    p_demo_te = demo_clf.predict_proba(X_demo[idx_te])[:, 1]
    p_mix_te = best_w_sig * p_cnn_te + (1.0 - best_w_sig) * p_feat_te
    p_demo_mix_te = best_w_demo * p_cnn_te + (1.0 - best_w_demo) * p_demo_te

    print("\n=== STRICT SUBJECT-HELD-OUT PPG TEST EVALUATION ===")
    eval_metrics("4. Optical PPG Hybrid (Segments)", y[idx_te], p_mix_te, ppg_th)
    eval_metrics("4b. Optical PPG + Demographics (Segments)", y[idx_te], p_demo_mix_te, ppg_demo_th)

    # Subject-level aggregated accuracy (averaging repeated segments per patient)
    df_s = pd.DataFrame({"gid": groups[idx_te], "y": y[idx_te], "p_sig": p_mix_te, "p_demo": p_demo_mix_te})
    df_sp = df_s.groupby("gid", as_index=False).mean(numeric_only=True)
    eval_metrics("4. Optical PPG Hybrid (Per-Patient)", df_sp["y"].values.astype(int), df_sp["p_sig"].values, ppg_th)
    eval_metrics("4b. Optical PPG + Demographics (Per-Patient)", df_sp["y"].values.astype(int), df_sp["p_demo"].values, ppg_demo_th)

    # ---- 3. Upgrade Cuffless Blood Pressure Calibrator across all 346 Subjects ----
    bp_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", Ridge(alpha=10.0)),
    ])
    bp_pipe.fit(X_bp[idx_trval], y_bp[idx_trval])
    bp_pred_te = bp_pipe.predict(X_bp[idx_te])
    sbp_mae = float(np.mean(np.abs(bp_pred_te[:, 0] - y_bp[idx_te, 0])))
    dbp_mae = float(np.mean(np.abs(bp_pred_te[:, 1] - y_bp[idx_te, 1])))
    print(f"  [BP Calibrator] Held-out (N_segs={len(idx_te)}): SBP MAE={sbp_mae:.2f} mmHg | DBP MAE={dbp_mae:.2f} mmHg")
    joblib.dump({"model": bp_pipe, "sbp_mae": round(sbp_mae, 2), "dbp_mae": round(dbp_mae, 2)}, os.path.join(MODELS_SCALED_DIR, "ppg_bp_estimator.pkl"))

    np.savez(
        os.path.join(MODELS_SCALED_DIR, "ppg_heldout_eval.npz"),
        y_seg=y[idx_te], p_seg=p_demo_mix_te,
        y_patient=df_sp["y"].values.astype(int), p_patient=df_sp["p_demo"].values,
    )

    opt_path = os.path.join(MODELS_SCALED_DIR, "optimal_thresholds.json")
    opt_cfg = json.load(open(opt_path, "r", encoding="utf-8")) if os.path.exists(opt_path) else {}
    opt_cfg["ppg"] = ppg_th
    opt_cfg["ppg_demo"] = ppg_demo_th
    opt_cfg["ppg_cnn_weight"] = float(best_w_sig)
    opt_cfg["ppg_demo_cnn_weight"] = float(best_w_demo)
    with open(opt_path, "w", encoding="utf-8") as f:
        json.dump(opt_cfg, f, indent=2)
    print(f"Updated {opt_path}: ppg={ppg_th}, ppg_demo={ppg_demo_th}, w_sig={best_w_sig}, w_demo={best_w_demo}")


if __name__ == "__main__":
    main()
