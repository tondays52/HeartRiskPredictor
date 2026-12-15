"""
Train supervised Retinal Cardiovascular / Atherosclerosis (CIMT) Classifiers
on Fundus_CIMT_2903 Dataset (N = 2,903 patients, 5,806 retinal fundus images).

Produces:
  1. models_scaled/retinal_cvd_cnn_scaled.keras  (128x128x3 fundus image classifier)
  2. models_scaled/retinal_cvd_cnn_scaled.tflite (compact TFLite for Render inference)
  3. models_scaled/retinal_morph_classifier.pkl  (supervised classifier on U-Net vascular biomarkers)
  4. models_scaled/retinal_heldout_eval.npz      (strict group=3 held-out predictions for meta-learner)
  5. Updates models_scaled/optimal_thresholds.json with 'retinal_cvd' threshold (tuned on group=2 val)
"""
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import cv2

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
try:
    import tf_keras as keras
except ImportError:
    from tensorflow import keras
layers = keras.layers

from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, brier_score_loss, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

np.random.seed(42)
tf.keras.utils.set_random_seed(42)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "Datasets", "dataset"))
CIMT_DIR = os.path.join(DS_DIR, "Fundus_CIMT_2903 Dataset")
INFO_PATH = os.path.join(DS_DIR, "data_info.json")
MODELS_SCALED_DIR = os.path.join(PROJECT_ROOT, "models_scaled")
sys.path.insert(0, PROJECT_ROOT)

from scripts.retinal_processing import extract_vascular_features


def preprocess_fundus_bgr(img_bgr: np.ndarray, size: int = 128) -> np.ndarray:
    """Standardize fundus image to [0, 1] RGB-BGR with CLAHE contrast on green vessel channel."""
    res = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    b, g, r = cv2.split(res)
    g_enh = clahe.apply(g)
    merged = cv2.merge([b, g_enh, r])
    return (merged.astype(np.float32) / 255.0)


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_score = 0.50, -1.0
    for th in np.linspace(0.20, 0.80, 61):
        pred = (y_prob >= th).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        tn = np.sum((pred == 0) & (y_true == 0))
        fn = np.sum((pred == 0) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        # Balanced clinical accuracy (Youden J + F1)
        score = 0.5 * (sens + spec)
        if score > best_score:
            best_score = score
            best_th = float(th)
    return round(best_th, 2)


def eval_split(name: str, y_true: np.ndarray, y_prob: np.ndarray, thresh: float):
    pred = (y_prob >= thresh).astype(int)
    cm = confusion_matrix(y_true, pred)
    tn, fp, fn, tp = cm.ravel()
    acc = accuracy_score(y_true, pred) * 100.0
    auc = roc_auc_score(y_true, y_prob)
    sens = tp / max(tp + fn, 1) * 100.0
    spec = tn / max(tn + fp, 1) * 100.0
    f1 = f1_score(y_true, pred, zero_division=0)
    brier = brier_score_loss(y_true, y_prob)
    print(f"  [{name}] N={len(y_true)} thresh={thresh:.2f} | Acc={acc:.2f}% | AUC={auc:.4f} | Sens={sens:.1f}% | Spec={spec:.1f}% | F1={f1:.4f} | Brier={brier:.4f}")
    return {"name": name, "acc": acc, "auc": auc, "sens": sens, "spec": spec, "f1": f1, "brier": brier}


def main():
    print("Loading Fundus_CIMT_2903 Dataset...")
    with open(INFO_PATH, "r", encoding="utf-8") as f:
        info = json.load(f)

    splits = {1: {"X": [], "X_raw": [], "y": [], "pid": []},
              2: {"X": [], "X_raw": [], "y": [], "pid": []},
              3: {"X": [], "X_raw": [], "y": [], "pid": []}}

    for pid, meta in info.items():
        grp = int(meta.get("group", 1))
        if grp not in splits:
            continue
        lbl = int(meta["label"])
        for eye_key in ("left_eye", "right_eye"):
            fn = meta.get(eye_key)
            if not fn:
                continue
            fp = os.path.join(CIMT_DIR, fn)
            img = cv2.imread(fp)
            if img is None:
                continue
            splits[grp]["X"].append(preprocess_fundus_bgr(img, 128))
            splits[grp]["X_raw"].append(cv2.resize(img, (128, 128)).astype(np.float32) / 255.0)
            splits[grp]["y"].append(lbl)
            splits[grp]["pid"].append(str(pid))

    for g in (1, 2, 3):
        splits[g]["X"] = np.asarray(splits[g]["X"], dtype=np.float32)
        splits[g]["X_raw"] = np.asarray(splits[g]["X_raw"], dtype=np.float32)
        splits[g]["y"] = np.asarray(splits[g]["y"], dtype=np.int32)
        splits[g]["pid"] = np.asarray(splits[g]["pid"])

    assert set(splits[1]["pid"]).isdisjoint(set(splits[2]["pid"]))
    assert set(splits[1]["pid"]).isdisjoint(set(splits[3]["pid"]))
    assert set(splits[2]["pid"]).isdisjoint(set(splits[3]["pid"]))
    print(f"Loaded strict patient-disjoint eyes: Train={len(splits[1]['y'])}, Val={len(splits[2]['y'])}, Test={len(splits[3]['y'])}")

    # ---------------- 1. Train Supervised Image CNN ----------------
    print("\n[1/2] Training Retinal CIMT Atherosclerosis CNN (128x128x3)...")
    inp = keras.Input(shape=(128, 128, 3))
    x = layers.RandomFlip("horizontal")(inp)
    x = layers.RandomContrast(0.10)(x)

    # Stem
    x = layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    for filters, stride in ((48, 2), (96, 2), (144, 2), (192, 1)):
        res = layers.Conv2D(filters, 1, strides=stride, padding="same", use_bias=False)(x)
        res = layers.BatchNormalization()(res)
        y = layers.SeparableConv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
        y = layers.BatchNormalization()(y)
        y = layers.Activation("relu")(y)
        y = layers.SeparableConv2D(filters, 3, strides=1, padding="same", use_bias=False)(y)
        y = layers.BatchNormalization()(y)
        x = layers.Add()([res, y])
        x = layers.Activation("relu")(x)

    p_avg = layers.GlobalAveragePooling2D()(x)
    p_max = layers.GlobalMaxPooling2D()(x)
    h = layers.Concatenate()([p_avg, p_max])
    h = layers.Dropout(0.35)(h)
    h = layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.l2(5e-4))(h)
    h = layers.Dropout(0.25)(h)
    out = layers.Dense(1, activation="sigmoid")(h)

    cnn = keras.Model(inp, out, name="Retinal_CIMT_CNN")
    lr_sched = keras.optimizers.schedules.CosineDecay(initial_learning_rate=1e-3, decay_steps=30 * (len(splits[1]["y"]) // 32 + 1), alpha=0.05)
    cnn.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_sched),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=splits[1]["y"])
    cnn.fit(
        splits[1]["X"], splits[1]["y"],
        validation_data=(splits[2]["X"], splits[2]["y"]),
        epochs=25,
        batch_size=32,
        class_weight={0: float(cw[0]), 1: float(cw[1])},
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=6, restore_best_weights=True),
        ],
        verbose=2,
    )

    p_val_eye = cnn.predict(splits[2]["X"], batch_size=64, verbose=0).ravel()
    ret_thresh = find_best_threshold(splits[2]["y"], p_val_eye)
    eval_split("Val Eye (group=2)", splits[2]["y"], p_val_eye, ret_thresh)

    p_te_eye = cnn.predict(splits[3]["X"], batch_size=64, verbose=0).ravel()
    eval_split("Test Eye Held-Out (group=3)", splits[3]["y"], p_te_eye, ret_thresh)

    # Patient-level prediction (average left + right eye probabilities)
    df_te = pd.DataFrame({"pid": splits[3]["pid"], "y": splits[3]["y"], "p": p_te_eye})
    df_pat = df_te.groupby("pid", as_index=False).agg({"y": "first", "p": "mean"})
    eval_split("Test Patient Held-Out (group=3)", df_pat["y"].values, df_pat["p"].values, ret_thresh)

    cnn_path = os.path.join(MODELS_SCALED_DIR, "retinal_cvd_cnn_scaled.keras")
    cnn.save(cnn_path)
    print(f"Saved {cnn_path}")

    # Export compact TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(cnn)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    tflite_path = os.path.join(MODELS_SCALED_DIR, "retinal_cvd_cnn_scaled.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_bytes)
    print(f"Saved {tflite_path} ({len(tflite_bytes)/1024:.1f} KB)")

    # ---------------- 2. Train Supervised Morphometric Biomarker Classifier ----------------
    print("\n[2/2] Extracting U-Net vascular morphometry & training Retinal Morphometric Classifier...")
    unet_path = os.path.join(MODELS_SCALED_DIR, "retinal_unet_scaled.keras")
    unet = keras.models.load_model(unet_path, compile=False)

    opt_path = os.path.join(MODELS_SCALED_DIR, "optimal_thresholds.json")
    opt_cfg = json.load(open(opt_path, "r", encoding="utf-8")) if os.path.exists(opt_path) else {}
    px_th = float(opt_cfg.get("retinal_pixel", 0.35))

    def extract_morph_batch(X_raw: np.ndarray, indices: np.ndarray) -> np.ndarray:
        sub = X_raw[indices]
        masks = unet.predict(sub, batch_size=64, verbose=0)[..., 0]
        feats = []
        for m in masks:
            bin_m = ((m >= px_th).astype(np.uint8)) * 255
            m224 = cv2.resize(bin_m, (224, 224), interpolation=cv2.INTER_NEAREST)
            vf = extract_vascular_features(m224)
            feats.append([
                float(vf["vessel_density"]),
                float(vf["mean_vessel_width_px"]),
                float(vf["branch_points"]),
                float(vf["tortuosity_index"]),
                float(vf["vessel_pixel_ratio"]),
            ])
        return np.asarray(feats, dtype=np.float32)

    # Balanced subset of group=1 for fast U-Net morphometry training (600 pos + 600 neg = 1200 eyes)
    pos_idx = np.where(splits[1]["y"] == 1)[0]
    neg_idx = np.where(splits[1]["y"] == 0)[0]
    rng = np.random.default_rng(42)
    n_take = min(650, len(pos_idx), len(neg_idx))
    tr_idx = np.concatenate([rng.choice(pos_idx, n_take, replace=False), rng.choice(neg_idx, n_take, replace=False)])
    rng.shuffle(tr_idx)

    X_m_tr = extract_morph_batch(splits[1]["X_raw"], tr_idx)
    y_m_tr = splits[1]["y"][tr_idx]
    X_m_te = extract_morph_batch(splits[3]["X_raw"], np.arange(len(splits[3]["y"])))
    y_m_te = splits[3]["y"]

    base_gb = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.85, random_state=42)
    morph_clf = Pipeline([
        ("scaler", RobustScaler()),
        ("clf", CalibratedClassifierCV(base_gb, method="sigmoid", cv=5)),
    ])
    morph_clf.fit(X_m_tr, y_m_tr)
    p_m_te = morph_clf.predict_proba(X_m_te)[:, 1]
    eval_split("Morph Classifier Held-Out (group=3)", y_m_te, p_m_te, 0.50)

    morph_path = os.path.join(MODELS_SCALED_DIR, "retinal_morph_classifier.pkl")
    joblib.dump(morph_clf, morph_path)
    print(f"Saved {morph_path}")

    # Save strict held-out test probabilities for Stage 7 Meta-Learner Calibration
    eval_npz = os.path.join(MODELS_SCALED_DIR, "retinal_heldout_eval.npz")
    np.savez(eval_npz, y_eye=splits[3]["y"], p_eye=p_te_eye, y_patient=df_pat["y"].values, p_patient=df_pat["p"].values)

    opt_cfg["retinal_cvd"] = ret_thresh
    with open(opt_path, "w", encoding="utf-8") as f:
        json.dump(opt_cfg, f, indent=2)
    print(f"Updated {opt_path} with retinal_cvd={ret_thresh}")


if __name__ == "__main__":
    main()
