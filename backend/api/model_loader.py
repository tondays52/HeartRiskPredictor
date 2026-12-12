"""
CardioRisk AI - Model Loader
Handles loading of TensorFlow / legacy Keras 2 models cleanly and provides fast inference helpers.
"""
import os
import sys
import joblib
import numpy as np
from typing import Any, Optional

# Configure clean TensorFlow runtime before import
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

tf: Any = None
keras: Any = None
TF_AVAILABLE = False

try:
    import tensorflow as tf  # type: ignore
    try:
        import tf_keras as keras  # type: ignore
    except ImportError:
        from tensorflow import keras  # type: ignore
    TF_AVAILABLE = True
    print(f"[OK] TensorFlow {getattr(tf, '__version__', '')} + Keras {getattr(keras, '__version__', '')} loaded successfully")
except ImportError as e:
    tf = None
    keras = None
    TF_AVAILABLE = False
    print(f"[INFO] TensorFlow not available: {e}")
except Exception as e:
    tf = None
    keras = None
    TF_AVAILABLE = False
    print(f"[INFO] TensorFlow error: {e}")

current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(backend_dir)


def load_model_safe(model_path: str):
    """Load a model safely, handling .keras, .h5, and .pkl/.joblib formats."""
    if not os.path.isabs(model_path):
        resolved_path = os.path.join(project_root, model_path)
        if not os.path.exists(resolved_path) and os.path.exists(model_path):
            resolved_path = os.path.abspath(model_path)
    else:
        resolved_path = model_path

    if not os.path.exists(resolved_path):
        print(f"[INFO] Model path does not exist: {resolved_path}")
        return None

    if resolved_path.endswith('.keras') or resolved_path.endswith('.h5'):
        if keras is not None:
            try:
                model = keras.models.load_model(resolved_path, compile=False)
                print(f"[OK] Loaded TF/Keras model from {resolved_path} (input={getattr(model, 'input_shape', None)})")
                return model
            except Exception as e:
                print(f"[INFO] Could not load TF model {resolved_path}: {e}")
                return None
        else:
            print(f"[INFO] TensorFlow / Keras not available, cannot load {resolved_path}")
            return None
    elif resolved_path.endswith('.pkl') or resolved_path.endswith('.joblib'):
        try:
            model = joblib.load(resolved_path)
            print(f"[OK] Loaded model from {resolved_path}")
            return model
        except Exception as e:
            print(f"[INFO] Could not load model {resolved_path}: {e}")
            return None
    else:
        print(f"[INFO] Unknown model format: {resolved_path}")
        return None


def predict_tensor_fast(model: Any, tensor: np.ndarray) -> np.ndarray:
    """
    Fast single-sample forward inference avoiding Keras .predict() dataset-wrapping
    and tf.function retracing overhead during real-time requests.
    """
    arr = np.asarray(tensor, dtype=np.float32)
    try:
        if tf is not None:
            out = model(tf.convert_to_tensor(arr), training=False)
            return out.numpy() if hasattr(out, "numpy") else np.asarray(out)
        return np.asarray(model.predict(arr, verbose=0))
    except Exception:
        return np.asarray(model.predict(arr, verbose=0))


def warmup_keras_model(model: Optional[Any]) -> None:
    """Run one dummy forward pass so TF graph tracing completes at startup."""
    if model is None:
        return
    try:
        in_shape = getattr(model, "input_shape", None)
        if not in_shape or len(in_shape) < 2:
            return
        concrete_shape = [1 if d is None else int(d) for d in in_shape]
        dummy = np.zeros(concrete_shape, dtype=np.float32)
        _ = predict_tensor_fast(model, dummy)
    except Exception:
        pass


def load_models():
    """Load all primary models with graceful fallback."""
    models: dict[str, Any] = {}

    tabular_path = os.path.join(project_root, "models", "tabular", "best_tabular_model.pkl")
    tabular_scaled_path = os.path.join(project_root, "models_scaled", "best_tabular_model_scaled.pkl")
    scaler_path = os.path.join(project_root, "models", "tabular", "scaler.pkl")

    tab_src = tabular_path if os.path.exists(tabular_path) else tabular_scaled_path
    if os.path.exists(tab_src):
        try:
            models['tabular'] = joblib.load(tab_src)
            print(f"[OK] Tabular model loaded ({os.path.basename(tab_src)})")
        except Exception as e:
            print(f"[INFO] Tabular model error: {e}")
            models['tabular'] = None
    else:
        models['tabular'] = None
        print("[INFO] Tabular model not found")

    if os.path.exists(scaler_path):
        try:
            models['scaler'] = joblib.load(scaler_path)
            print("[OK] Scaler loaded")
        except Exception as e:
            print(f"[INFO] Scaler error: {e}")
            models['scaler'] = None
    else:
        models['scaler'] = None
        print("[INFO] Scaler not found")

    # 12-Lead ECG 1D-CNN (fallback cleanly to lightweight scaled checkpoint when full weights omitted)
    ecg_primary = os.path.join(project_root, "models", "ecg", "ecg_cnn_final.keras")
    ecg_scaled = os.path.join(project_root, "models_scaled", "ecg_cnn_scaled.keras")
    models['ecg'] = load_model_safe(ecg_primary if os.path.exists(ecg_primary) else ecg_scaled)

    # Heart Sound 2D-CNN (prefer .keras which loads cleanly under tf_keras)
    hs_keras = os.path.join(project_root, "models", "audio", "heart_sound_cnn.keras")
    hs_scaled = os.path.join(project_root, "models_scaled", "heart_sound_cnn_scaled.keras")
    hs_h5 = os.path.join(project_root, "models", "audio", "heart_sound_cnn.h5")
    hs_path = hs_keras if os.path.exists(hs_keras) else (hs_scaled if os.path.exists(hs_scaled) else hs_h5)
    models['heart_sound'] = load_model_safe(hs_path)

    # PPG Optical 1D-CNN Model
    ppg_primary = os.path.join(project_root, "models", "ppg_cnn_model.keras")
    ppg_scaled = os.path.join(project_root, "models_scaled", "ppg_cnn_scaled.keras")
    models['ppg'] = load_model_safe(ppg_primary if os.path.exists(ppg_primary) else ppg_scaled)

    # SCG Accelerometer 1D-CNN Model
    scg_primary = os.path.join(project_root, "models", "scg_cnn_model.keras")
    scg_scaled = os.path.join(project_root, "models_scaled", "scg_cnn_scaled.keras")
    models['scg'] = load_model_safe(scg_primary if os.path.exists(scg_primary) else scg_scaled)

    # Retinal Fundus U-Net Model
    ret_primary = os.path.join(project_root, "models", "retinal_unet_model.keras")
    ret_scaled = os.path.join(project_root, "models_scaled", "retinal_unet_scaled.keras")
    models['retinal'] = load_model_safe(ret_primary if os.path.exists(ret_primary) else ret_scaled)

    return models
