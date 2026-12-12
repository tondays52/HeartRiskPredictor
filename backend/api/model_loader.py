"""
CardioRisk AI - Model Loader
Handles loading of TensorFlow / legacy Keras 2 models and lightweight LiteRT / TFLite models
cleanly and provides fast thread-safe inference helpers.
"""
import os
import threading
import joblib
import numpy as np
from typing import Any, Optional, Tuple

# Configure clean runtime before import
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

TFLiteInterpreter: Any = None
try:
    from ai_edge_litert.interpreter import Interpreter as TFLiteInterpreter  # type: ignore
    print("[OK] LiteRT (ai-edge-litert) TFLite interpreter loaded successfully")
except ImportError:
    if tf is not None and hasattr(tf, "lite"):
        TFLiteInterpreter = tf.lite.Interpreter

current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(backend_dir)


class TFLiteModelWrapper:
    """Keras-compatible thread-safe wrapper around a TFLite / LiteRT Interpreter."""

    is_tflite = True

    def __init__(self, model_path: str, num_threads: int = 2) -> None:
        if TFLiteInterpreter is None:
            raise RuntimeError("No TFLite interpreter available (install ai-edge-litert or tensorflow)")
        self._model_path = model_path
        self._lock = threading.Lock()
        self._interpreter = TFLiteInterpreter(model_path=model_path, num_threads=num_threads)
        self._interpreter.allocate_tensors()
        self._in_det = self._interpreter.get_input_details()[0]
        self._out_det = self._interpreter.get_output_details()[0]
        raw_shape = [int(d) for d in self._in_det["shape"]]
        self.input_shape: Tuple[Optional[int], ...] = (None, *raw_shape[1:]) if len(raw_shape) >= 2 else tuple(raw_shape)

    def predict(self, tensor: np.ndarray, verbose: int = 0) -> np.ndarray:
        arr = np.asarray(tensor, dtype=self._in_det["dtype"])
        if arr.ndim == len(self.input_shape) - 1:
            arr = arr[np.newaxis, ...]
        with self._lock:
            expected_shape = list(self._interpreter.get_input_details()[0]["shape"])
            if list(arr.shape) != expected_shape:
                self._interpreter.resize_tensor_input(self._in_det["index"], list(arr.shape), strict=False)
                self._interpreter.allocate_tensors()
                self._in_det = self._interpreter.get_input_details()[0]
                self._out_det = self._interpreter.get_output_details()[0]
            self._interpreter.set_tensor(self._in_det["index"], arr)
            self._interpreter.invoke()
            out = self._interpreter.get_tensor(self._out_det["index"])
            return np.array(out, copy=True)

    def __call__(self, tensor: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self.predict(tensor)


def _resolve_tflite_sibling(path: str) -> Optional[str]:
    stem, ext = os.path.splitext(path)
    if ext.lower() == ".tflite" and os.path.exists(path):
        return path
    cand = f"{stem}.tflite"
    return cand if os.path.exists(cand) else None


def load_model_safe(model_path: str):
    """Load a model safely, handling .keras, .h5, .tflite, and .pkl/.joblib formats."""
    if not os.path.isabs(model_path):
        resolved_path = os.path.join(project_root, model_path)
        if not os.path.exists(resolved_path) and os.path.exists(model_path):
            resolved_path = os.path.abspath(model_path)
    else:
        resolved_path = model_path

    if resolved_path.endswith(".tflite"):
        if os.path.exists(resolved_path) and TFLiteInterpreter is not None:
            try:
                model = TFLiteModelWrapper(resolved_path)
                print(f"[OK] Loaded TFLite model from {resolved_path} (input={model.input_shape})")
                return model
            except Exception as e:
                print(f"[INFO] Could not load TFLite model {resolved_path}: {e}")
        return None

    if resolved_path.endswith(".keras") or resolved_path.endswith(".h5"):
        if keras is not None and os.path.exists(resolved_path):
            try:
                model = keras.models.load_model(resolved_path, compile=False)
                print(f"[OK] Loaded TF/Keras model from {resolved_path} (input={getattr(model, 'input_shape', None)})")
                return model
            except Exception as e:
                print(f"[INFO] Could not load TF model {resolved_path}: {e}")
        tflite_sib = _resolve_tflite_sibling(resolved_path)
        if tflite_sib and TFLiteInterpreter is not None:
            try:
                model = TFLiteModelWrapper(tflite_sib)
                print(f"[OK] Loaded TFLite fallback from {tflite_sib} (input={model.input_shape})")
                return model
            except Exception as e:
                print(f"[INFO] Could not load TFLite fallback {tflite_sib}: {e}")
        if not os.path.exists(resolved_path) and not tflite_sib:
            print(f"[INFO] Model path does not exist: {resolved_path}")
        elif keras is None and not tflite_sib:
            print(f"[INFO] TensorFlow / LiteRT not available, cannot load {resolved_path}")
        return None

    if not os.path.exists(resolved_path):
        print(f"[INFO] Model path does not exist: {resolved_path}")
        return None

    if resolved_path.endswith(".pkl") or resolved_path.endswith(".joblib"):
        try:
            model = joblib.load(resolved_path)
            print(f"[OK] Loaded model from {resolved_path}")
            return model
        except Exception as e:
            print(f"[INFO] Could not load model {resolved_path}: {e}")
            return None

    print(f"[INFO] Unknown model format: {resolved_path}")
    return None


def predict_tensor_fast(model: Any, tensor: np.ndarray) -> np.ndarray:
    """
    Fast single-sample forward inference avoiding Keras .predict() dataset-wrapping
    and supporting lightweight TFLiteModelWrapper instances cleanly.
    """
    arr = np.asarray(tensor, dtype=np.float32)
    if getattr(model, "is_tflite", False):
        return np.asarray(model.predict(arr, verbose=0))
    try:
        if tf is not None:
            out = model(tf.convert_to_tensor(arr), training=False)
            return out.numpy() if hasattr(out, "numpy") else np.asarray(out)
        return np.asarray(model.predict(arr, verbose=0))
    except Exception:
        return np.asarray(model.predict(arr, verbose=0))


def warmup_keras_model(model: Optional[Any]) -> None:
    """Run one dummy forward pass so TF graph tracing / TFLite buffers warm up at startup."""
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


def _pick_checkpoint(primary: str, scaled_keras: str, scaled_tflite: str, legacy_h5: Optional[str] = None) -> str:
    if keras is not None:
        if os.path.exists(primary):
            return primary
        if os.path.exists(scaled_keras):
            return scaled_keras
    if TFLiteInterpreter is not None and os.path.exists(scaled_tflite):
        return scaled_tflite
    if legacy_h5 and keras is not None and os.path.exists(legacy_h5):
        return legacy_h5
    if os.path.exists(scaled_keras):
        return scaled_keras
    return scaled_tflite


def load_models():
    """Load all primary models with graceful fallback to scaled Keras or compact TFLite."""
    models: dict[str, Any] = {}

    tabular_path = os.path.join(project_root, "models", "tabular", "best_tabular_model.pkl")
    tabular_scaled_path = os.path.join(project_root, "models_scaled", "best_tabular_model_scaled.pkl")
    scaler_path = os.path.join(project_root, "models", "tabular", "scaler.pkl")

    tab_src = tabular_path if os.path.exists(tabular_path) else tabular_scaled_path
    if os.path.exists(tab_src):
        try:
            models["tabular"] = joblib.load(tab_src)
            print(f"[OK] Tabular model loaded ({os.path.basename(tab_src)})")
        except Exception as e:
            print(f"[INFO] Tabular model error: {e}")
            models["tabular"] = None
    else:
        models["tabular"] = None
        print("[INFO] Tabular model not found")

    if os.path.exists(scaler_path):
        try:
            models["scaler"] = joblib.load(scaler_path)
            print("[OK] Scaler loaded")
        except Exception as e:
            print(f"[INFO] Scaler error: {e}")
            models["scaler"] = None
    else:
        models["scaler"] = None
        print("[INFO] Scaler not found")

    models["ecg"] = load_model_safe(_pick_checkpoint(
        os.path.join(project_root, "models", "ecg", "ecg_cnn_final.keras"),
        os.path.join(project_root, "models_scaled", "ecg_cnn_scaled.keras"),
        os.path.join(project_root, "models_scaled", "ecg_cnn_scaled.tflite"),
    ))
    models["heart_sound"] = load_model_safe(_pick_checkpoint(
        os.path.join(project_root, "models", "audio", "heart_sound_cnn.keras"),
        os.path.join(project_root, "models_scaled", "heart_sound_cnn_scaled.keras"),
        os.path.join(project_root, "models_scaled", "heart_sound_cnn_scaled.tflite"),
        legacy_h5=os.path.join(project_root, "models", "audio", "heart_sound_cnn.h5"),
    ))
    models["ppg"] = load_model_safe(_pick_checkpoint(
        os.path.join(project_root, "models", "ppg_cnn_model.keras"),
        os.path.join(project_root, "models_scaled", "ppg_cnn_scaled.keras"),
        os.path.join(project_root, "models_scaled", "ppg_cnn_scaled.tflite"),
    ))
    models["scg"] = load_model_safe(_pick_checkpoint(
        os.path.join(project_root, "models", "scg_cnn_model.keras"),
        os.path.join(project_root, "models_scaled", "scg_cnn_scaled.keras"),
        os.path.join(project_root, "models_scaled", "scg_cnn_scaled.tflite"),
    ))
    models["retinal"] = load_model_safe(_pick_checkpoint(
        os.path.join(project_root, "models", "retinal_unet_model.keras"),
        os.path.join(project_root, "models_scaled", "retinal_unet_scaled.keras"),
        os.path.join(project_root, "models_scaled", "retinal_unet_scaled.tflite"),
    ))

    return models
