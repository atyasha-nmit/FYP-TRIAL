# ==============================================================================
# app.py — DriftSense Backend (Option B: File-based History + Hybrid Frontend)
# ------------------------------------------------------------------------------
# - Supports DIMACS/CNF, CSV, JSON, TXT
# - TensorFlow Autoencoder (if available) with deterministic seed, else fallback
# - Fixed or Dynamic threshold
# - Saves analyses to ./history/ (raw file + <id>.json)
# - Maintains ./history/history.json index
# - Routes:
#       GET  /                 -> index.html
#       POST /analyze          -> analyze dataset, save history, return results
#       GET  /history          -> list previous analyses (latest first)
#       GET  /history/<id>     -> fetch full result payload
#       GET  /health           -> backend status
# ==============================================================================

import os
import io
import re
import csv
import json
import uuid
import time
import random
from datetime import datetime
from typing import List, Dict, Tuple
import numpy as np
from flask import Flask, request, jsonify, render_template, abort, send_file

# ----------------------------- Configuration --------------------------------- #
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "autoencoder.keras")

HISTORY_DIR = "history"
HISTORY_INDEX_PATH = os.path.join(HISTORY_DIR, "history.json")  # master index

# Stable fixed drift threshold (repeatable)
FIXED_THRESHOLD = float(os.environ.get("DRIFT_FIXED_THRESHOLD", "0.02"))

# Deterministic seed
SEED = int(os.environ.get("DRIFT_SEED", "42"))

# Use fixed threshold (True) or mean+3σ dynamic (False)
USE_FIXED_THRESHOLD = True

# Ensure directories exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)

# Deterministic seeds
random.seed(SEED)
np.random.seed(SEED)

# Silence TensorFlow logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# TensorFlow import
TF_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers, losses
    TF_AVAILABLE = True
    tf.random.set_seed(SEED)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
except Exception:
    TF_AVAILABLE = False

# ----------------------------- Flask App ------------------------------------- #
app = Flask(__name__)

# ----------------------------- Utility Functions ----------------------------- #
def _safe_filename(name: str) -> str:
    if not name:
        return "uploaded.txt"
    base = os.path.basename(name)
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
    return base or "uploaded.txt"

def _now_iso() -> str:
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

def _read_history_index() -> List[Dict]:
    """Read master history index; returns [] if none."""
    if not os.path.exists(HISTORY_INDEX_PATH):
        return []
    try:
        with open(HISTORY_INDEX_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
    except Exception:
        pass
    return []

def _write_history_index(items: List[Dict]) -> None:
    """Write master history index atomically."""
    tmp = HISTORY_INDEX_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    os.replace(tmp, HISTORY_INDEX_PATH)

def compute_hist(values: np.ndarray, bins: int = 10) -> Dict[str, List[float]]:
    """Return dict with 'bins' (edges) and 'counts' for histogram."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"bins": [], "counts": []}
    counts, edges = np.histogram(values, bins=bins)
    return {"bins": edges.tolist(), "counts": counts.astype(int).tolist()}

# ----------------------------- Format Detection ------------------------------ #
def sniff_format(text: str) -> str:
    """
    Heuristic format detection.
    Returns: 'dimacs', 'csv', 'json', or 'txt'
    """
    t = text.strip()
    # JSON
    if (t.startswith("{") and t.endswith("}")) or (t.startswith("[") and t.endswith("]")):
        try:
            json.loads(t)
            return "json"
        except Exception:
            pass
    # DIMACS
    dimacs_hits = 0
    for ln in t.splitlines()[:200]:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("c ") or s.startswith("p "):
            dimacs_hits += 1
        if s.endswith(" 0") or s.endswith("\t0"):
            dimacs_hits += 1
    if dimacs_hits >= 2:
        return "dimacs"
    # CSV
    if "," in t:
        rows = [r for r in t.splitlines() if r.strip()]
        if rows:
            counts = [r.count(",") for r in rows[:50]]
            if len(set(counts)) <= 3:
                return "csv"
    return "txt"

# ------------------------------- Parsers ------------------------------------- #
def parse_dimacs_text(text: str, max_len: int = 64) -> np.ndarray:
    traces: List[np.ndarray] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("c") or line.startswith("p"):
            continue
        vals: List[int] = []
        for tok in line.split():
            if tok == "0":
                break
            try:
                vals.append(abs(int(tok)))
            except ValueError:
                pass
        if not vals:
            continue
        v = np.array(vals, dtype=np.float32)
        v = np.pad(v[:max_len], (0, max_len - len(v[:max_len])))
        traces.append(v)
    return np.vstack(traces) if traces else np.zeros((1, max_len), dtype=np.float32)

def parse_csv_text(text: str) -> np.ndarray:
    f = io.StringIO(text)
    reader = csv.reader(f)
    rows = [r for r in reader if any(c.strip() for c in r)]
    if not rows:
        return np.zeros((1, 8), dtype=np.float32)
    n_cols = max(len(r) for r in rows)
    data = []
    for r in rows:
        r = (r + [""] * (n_cols - len(r)))[:n_cols]
        row = []
        for v in r:
            v = v.strip()
            try:
                row.append(float(v))
            except Exception:
                row.append(float(len(v)))
        data.append(row)
    return np.array(data, dtype=np.float32)

def parse_json_text(text: str) -> np.ndarray:
    try:
        obj = json.loads(text)
    except Exception:
        return np.zeros((1, 8), dtype=np.float32)
    if isinstance(obj, list) and obj and isinstance(obj[0], list):
        return np.array(obj, dtype=np.float32)
    if isinstance(obj, list) and (not obj or isinstance(obj[0], dict)):
        keys = sorted({k for r in obj if isinstance(r, dict) for k in r.keys()})
        rows = []
        for r in obj:
            row = []
            for k in keys:
                v = r.get(k, 0)
                row.append(float(v) if isinstance(v, (int, float)) else float(len(str(v))))
            rows.append(row)
        return np.array(rows, dtype=np.float32)
    if isinstance(obj, dict):
        keys = list(obj.keys())
        L = max((len(v) for v in obj.values() if isinstance(v, list)), default=0)
        rows = []
        for i in range(L):
            row = []
            for k in keys:
                col = obj.get(k, [])
                v = col[i] if isinstance(col, list) and i < len(col) else 0
                row.append(float(v) if isinstance(v, (int, float)) else float(len(str(v))))
            rows.append(row)
        return np.array(rows, dtype=np.float32)
    return np.zeros((1, 8), dtype=np.float32)

def parse_txt_text(text: str, max_len: int = 64) -> np.ndarray:
    traces = []
    for raw in text.splitlines():
        tokens = raw.strip().split()
        vals = []
        label_map = {}
        next_id = 1
        for tok in tokens:
            try:
                vals.append(abs(float(tok)))
            except ValueError:
                if tok not in label_map:
                    label_map[tok] = next_id
                    next_id += 1
                vals.append(float(label_map[tok]))
        if vals:
            v = np.array(vals[:max_len], dtype=np.float32)
            v = np.pad(v, (0, max_len - len(v)))
            traces.append(v)
    return np.vstack(traces) if traces else np.zeros((1, max_len), dtype=np.float32)

# --------------------------- Normalization ----------------------------------- #
def minmax_scale(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_min = np.min(X, axis=0, keepdims=True)
    x_max = np.max(X, axis=0, keepdims=True)
    denom = np.where(x_max - x_min == 0, 1.0, x_max - x_min)
    Xn = (X - x_min) / denom
    return Xn, x_min, x_max

# ---------------------------- Autoencoder (TF) ------------------------------- #
def build_autoencoder(input_dim: int, bottleneck: int = 16):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(128, activation="relu")(inp)
    x = layers.Dense(64, activation="relu")(x)
    z = layers.Dense(bottleneck, activation="relu", name="bottleneck")(x)
    x = layers.Dense(64, activation="relu")(z)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(input_dim, activation="sigmoid")(x)
    model = models.Model(inp, out)
    model.compile(optimizer=optimizers.Adam(1e-3), loss=losses.MeanSquaredError())
    return model

def get_or_train_autoencoder(Xn: np.ndarray):
    if os.path.exists(MODEL_PATH):
        try:
            model = models.load_model(MODEL_PATH, compile=True)
            return model, "loaded"
        except Exception:
            pass
    input_dim = Xn.shape[1]
    model = build_autoencoder(input_dim, bottleneck=min(16, max(4, input_dim // 4)))
    cb = [tf.keras.callbacks.EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)]
    model.fit(Xn, Xn, epochs=30, batch_size=32, verbose=0, callbacks=cb)
    try:
        model.save(MODEL_PATH)
    except Exception:
        pass
    return model, "trained"

def errors_autoencoder(Xn: np.ndarray) -> Tuple[np.ndarray, str]:
    model, how = get_or_train_autoencoder(Xn)
    pred = model.predict(Xn, verbose=0)
    mse = np.mean((Xn - pred) ** 2, axis=1)
    return mse, how

def errors_statistical(Xn: np.ndarray) -> np.ndarray:
    return np.var(Xn, axis=1)

# ---------------------------- Drift Detection -------------------------------- #
def detect_drift(errors: np.ndarray) -> Tuple[float, List[int], str]:
    if USE_FIXED_THRESHOLD:
        thr = float(FIXED_THRESHOLD)
        mode = f"fixed({thr:.5f})"
    else:
        mu, sd = float(np.mean(errors)), float(np.std(errors))
        thr = mu + 3.0 * sd
        mode = "dynamic(mean+3σ)"
    drift_idx = np.where(errors > thr)[0].tolist()
    return float(thr), drift_idx, mode

# ------------------------------- Flask Routes -------------------------------- #
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    payload = request.get_json(silent=True)
    if not payload or "content" not in payload:
        return jsonify({"error": "Missing 'content' in request body"}), 400

    raw = payload["content"]
    filename = _safe_filename(payload.get("filename") or "uploaded.txt")
    if not raw.strip():
        return jsonify({"error": "Empty content provided"}), 400

    detected = sniff_format(raw)
    try:
        if detected == "dimacs":
            X = parse_dimacs_text(raw)
        elif detected == "csv":
            X = parse_csv_text(raw)
        elif detected == "json":
            X = parse_json_text(raw)
        else:
            X = parse_txt_text(raw)
    except Exception as e:
        return jsonify({"error": f"Failed to parse as {detected}: {e}"}), 400

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        return jsonify({"error": f"Parsed matrix has invalid shape: {X.shape}"}), 400

    Xn, _, _ = minmax_scale(X)

    if TF_AVAILABLE:
        try:
            errs, ae_mode = errors_autoencoder(Xn)
            engine = f"autoencoder({ae_mode})"
        except Exception:
            errs = errors_statistical(Xn)
            engine = "statistical"
    else:
        errs = errors_statistical(Xn)
        engine = "statistical"

    threshold, drift_points, thr_mode = detect_drift(errs)
    hist_all = compute_hist(errs, bins=10)
    drift_values = errs[drift_points] if len(drift_points) else np.array([])
    hist_drift = compute_hist(drift_values, bins=10)

    resp = {
        "errors": [float(e) for e in errs],
        "drift_points": drift_points,
        "threshold": float(threshold),
        "threshold_mode": thr_mode,
        "total_traces": int(X.shape[0]),
        "max_error": float(np.max(errs)),
        "mean_error": float(np.mean(errs)),
        "std_error": float(np.std(errs)),
        "detected_format": detected,
        "engine": engine,
        "seed": SEED,
        "hist_all": hist_all,
        "hist_drift": hist_drift,
        "filename": filename,
    }

    analysis_id = str(uuid.uuid4())
    ts = int(time.time())
    ts_iso = _now_iso()

    try:
        with open(os.path.join(HISTORY_DIR, f"{analysis_id}__{filename}"), "w", encoding="utf-8") as f:
            f.write(raw)
        with open(os.path.join(HISTORY_DIR, f"{analysis_id}.json"), "w", encoding="utf-8") as f:
            json.dump(resp, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    index_items = _read_history_index()
    index_items.insert(0, {
        "id": analysis_id,
        "ts": ts,
        "ts_iso": ts_iso,
        "filename": filename,
        "detected_format": detected,
        "total_traces": int(X.shape[0]),
        "drift_count": len(drift_points),
        "engine": engine,
        "threshold": float(threshold),
        "threshold_mode": thr_mode,
    })
    index_items = index_items[:200]
    _write_history_index(index_items)

    resp["history_id"] = analysis_id
    return jsonify(resp), 200

@app.route("/history", methods=["GET"])
def list_history():
    items = _read_history_index()
    items.sort(key=lambda x: x.get("ts", 0), reverse=True)
    return jsonify({"items": items}), 200

@app.route("/history/<hid>", methods=["GET"])
def get_history(hid: str):
    path = os.path.join(HISTORY_DIR, f"{hid}.json")
    if not os.path.exists(path):
        return abort(404)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return jsonify(data), 200

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "ok": True,
        "tf_available": TF_AVAILABLE,
        "model_exists": os.path.exists(MODEL_PATH),
        "fixed_threshold": FIXED_THRESHOLD,
        "use_fixed_threshold": USE_FIXED_THRESHOLD,
        "seed": SEED
    }), 200

# ------------------------------------ Main ------------------------------------ #
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
