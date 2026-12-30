
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # hide TensorFlow info/warning messages

import csv
import json
import logging
import random
import re
import sys
import threading
import time
import webbrowser

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image, ImageOps, UnidentifiedImageError
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "model")

# Paths created by the training notebook (BASE_DIR\run\best_model.keras).
NOTEBOOK_BASE = r"C:\Users\ADMIN\Desktop\Butterfly_Classification__\butterfly_data"
# Project layout: <project>/app.py + <project>/butterfly_data/{run,train,test,*.csv}
DATA_DIR = os.path.join(APP_DIR, "butterfly_data")

# The app uses the first file that exists in each list. Set MODEL_PATH /
# TRAIN_CSV / CLASS_NAMES_JSON environment variables to override.
MODEL_CANDIDATES = [
    os.environ.get("MODEL_PATH", ""),
    os.path.join(MODEL_DIR, "resnet50_butterfly_final.keras"),
    os.path.join(MODEL_DIR, "best_model.keras"),
    os.path.join(APP_DIR, "best_model.keras"),
    os.path.join(DATA_DIR, "run", "resnet50_butterfly_final.keras"),
    os.path.join(DATA_DIR, "run", "best_model.keras"),
    os.path.join(NOTEBOOK_BASE, "run", "resnet50_butterfly_final.keras"),
    os.path.join(NOTEBOOK_BASE, "run", "best_model.keras"),
]
NAMES_JSON_CANDIDATES = [
    os.environ.get("CLASS_NAMES_JSON", ""),
    os.path.join(MODEL_DIR, "class_names.json"),
    os.path.join(DATA_DIR, "run", "class_names.json"),
    os.path.join(NOTEBOOK_BASE, "run", "class_names.json"),
]
# The notebook builds class order with pd.factorize(label) on Training_set.csv.
# If class_names.json does not exist, the same order is rebuilt from this CSV.
TRAIN_CSV_CANDIDATES = [
    os.environ.get("TRAIN_CSV", ""),
    os.path.join(MODEL_DIR, "Training_set.csv"),
    os.path.join(APP_DIR, "Training_set.csv"),
    os.path.join(DATA_DIR, "Training_set.csv"),
    os.path.join(NOTEBOOK_BASE, "Training_set.csv"),
]

# Folder with the training photos (used for the sample-photo gallery).
TRAIN_DIR_CANDIDATES = [
    os.environ.get("TRAIN_DIR", ""),
    os.path.join(APP_DIR, "train"),
    os.path.join(MODEL_DIR, "train"),
    os.path.join(DATA_DIR, "train"),
    os.path.join(NOTEBOOK_BASE, "train"),
]
THUMB_DIR = os.path.join(APP_DIR, ".thumb_cache")

# Test-set photos (Testing_set.csv images) used by the "Test predictions" browser.
TEST_DIR_CANDIDATES = [
    os.environ.get("TEST_DIR", ""),
    os.path.join(APP_DIR, "test"),
    os.path.join(MODEL_DIR, "test"),
    os.path.join(DATA_DIR, "test"),
    os.path.join(NOTEBOOK_BASE, "test"),
]
# predictions_resnet50.csv (columns: filename, predicted, confidence) written by notebook section 13.
PRED_CSV_CANDIDATES = [
    os.environ.get("PRED_CSV", ""),
    os.path.join(APP_DIR, "predictions_resnet50.csv"),
    os.path.join(MODEL_DIR, "predictions_resnet50.csv"),
    os.path.join(DATA_DIR, "run", "predictions_resnet50.csv"),
    os.path.join(NOTEBOOK_BASE, "run", "predictions_resnet50.csv"),
]
# Training outputs: classification_report.txt and the three PNG charts.
RUN_DIR_CANDIDATES = [
    os.environ.get("RUN_DIR", ""),
    os.path.join(DATA_DIR, "run"),
    os.path.join(MODEL_DIR, "run"),
    os.path.join(APP_DIR, "run"),
    os.path.join(NOTEBOOK_BASE, "run"),
]
RUN_IMAGES = {                  # URL key -> file written by the notebook
    "accuracy": "validation accuracy.png",
    "loss": "validation loss.png",
    "confusion": "confusion matrix.png",
}
CONF_HIGH, CONF_MID = 70.0, 40.0   # same thresholds as the result pane in index.html
PRED_PAGE_SIZE = 24

# Facts about the training run (from the notebook), shown in the "Model" section.
MODEL_INFO = {
    "train_images": 6499, "train_split": 4549, "valid_split": 975, "test_split": 975,
    "official_test": 2786, "val_accuracy": 91.49, "unfrozen_layers": 40,
    "head_epochs": 8, "tune_epochs": 20,
}
GALLERY_MIN_PHOTOS = 10        # every species shows at least this many photos (if the dataset has them)

IMAGE_SIZE = (224, 224)        # must match image_size in the notebook
TOP_K = 5
ALLOWED_EXT = {"jpg", "jpeg", "png", "webp", "bmp"}
MAX_UPLOAD_MB = 10
MODEL_LABEL = "ResNet50"
TEST_ACCURACY = 93.33          # held-out test accuracy printed by the notebook (set None to hide)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("werkzeug").setLevel(logging.ERROR)   # hides the development-server warning
log = logging.getLogger("wingid")


# --------------------------------------------------------------------------- #
# Model + class names
# --------------------------------------------------------------------------- #
def first_existing(paths):
    return next((p for p in paths if p and os.path.isfile(p)), None)


def load_class_names():
    json_path = first_existing(NAMES_JSON_CANDIDATES)
    if json_path:
        with open(json_path, encoding="utf-8") as f:
            names = json.load(f)
        log.info("Class names: %s (%d)", json_path, len(names))
        return names

    csv_path = first_existing(TRAIN_CSV_CANDIDATES)
    if csv_path:
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            labels = [row["label"] for row in csv.DictReader(f)]
        names = list(dict.fromkeys(labels))      # order of first appearance == pd.factorize
        log.info("Class names rebuilt from %s (%d)", csv_path, len(names))
        try:                                      # cache for next start
            os.makedirs(MODEL_DIR, exist_ok=True)
            with open(os.path.join(MODEL_DIR, "class_names.json"), "w", encoding="utf-8") as f:
                json.dump(names, f, indent=2)
        except OSError:
            pass
        return names

    raise FileNotFoundError(
        "Class names not found. Put class_names.json or Training_set.csv in the 'model' "
        "folder, or set the CLASS_NAMES_JSON / TRAIN_CSV environment variable."
    )


def load_assets():
    model_path = first_existing(MODEL_CANDIDATES)
    if model_path is None:
        raise FileNotFoundError(
            "Model file not found. Copy best_model.keras (or resnet50_butterfly_final.keras) "
            f"into '{MODEL_DIR}', or set the MODEL_PATH environment variable."
        )
    log.info("Loading model: %s", model_path)
    model = tf.keras.models.load_model(model_path, compile=False)
    class_names = load_class_names()

    n_out = model.output_shape[-1]
    if n_out != len(class_names):
        raise ValueError(
            f"The model predicts {n_out} classes but {len(class_names)} class names were loaded. "
            "Use the Training_set.csv that the model was trained on."
        )
    model.predict(np.zeros((1, *IMAGE_SIZE, 3), dtype=np.float32), verbose=0)   # warm-up
    log.info("Ready: %d species", len(class_names))
    return model, class_names


model, class_names = load_assets()


def load_dataset_index():
    """Map each species to its training photos so the UI can show a gallery."""
    csv_path = first_existing(TRAIN_CSV_CANDIDATES)
    train_dir = next((d for d in TRAIN_DIR_CANDIDATES if d and os.path.isdir(d)), None)
    by_label = {}
    if csv_path and train_dir:
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                by_label.setdefault(row["label"], []).append(row["filename"])
        log.info("Gallery photos: %s (%d species)", train_dir, len(by_label))
    else:
        log.warning("Gallery disabled: train folder or Training_set.csv not found.")
    return by_label, train_dir


images_by_label, TRAIN_IMG_DIR = load_dataset_index()


def natural_key(name):
    m = re.search(r"(\d+)", name)
    return (int(m.group(1)) if m else 0, name)


def level_of(pct):
    return "high" if pct >= CONF_HIGH else "mid" if pct >= CONF_MID else "low"


def load_predictions():
    """Read predictions_resnet50.csv -> list of dicts (confidence converted to percent)."""
    path = first_existing(PRED_CSV_CANDIDATES)
    if not path:
        log.warning("Predictions disabled: predictions_resnet50.csv not found.")
        return [], None
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                pct = round(float(r["confidence"]) * 100, 2)
            except (KeyError, ValueError):
                continue
            rows.append({"file": r["filename"], "label": r["predicted"], "confidence": pct,
                         "level": level_of(pct)})
    rows.sort(key=lambda r: natural_key(r["file"]))
    log.info("Predictions: %s (%d rows)", path, len(rows))
    return rows, path


def load_report():
    """Parse classification_report.txt written by the notebook (sklearn text format)."""
    run_dir = next((d for d in RUN_DIR_CANDIDATES if d and os.path.isdir(d)), None)
    report = {"classes": [], "accuracy": None, "macro": None, "weighted": None}
    if run_dir is None:
        return report, None
    path = os.path.join(run_dir, "classification_report.txt")
    if not os.path.isfile(path):
        return report, run_dir
    num = r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)\s*$"
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"^\s*(.+?)\s+" + num, line)
            if m:
                name, p, r_, f1, sup = m.groups()
                entry = {"precision": float(p), "recall": float(r_), "f1": float(f1), "support": int(sup)}
                if name == "macro avg":
                    report["macro"] = entry
                elif name == "weighted avg":
                    report["weighted"] = entry
                else:
                    report["classes"].append({"label": name, **entry})
                continue
            m = re.match(r"^\s*accuracy\s+([0-9.]+)\s+(\d+)\s*$", line)
            if m:
                report["accuracy"] = float(m.group(1)) * 100
    return report, run_dir


pred_rows, PRED_PATH = load_predictions()
pred_files = {r["file"] for r in pred_rows}
TEST_IMG_DIR = next((d for d in TEST_DIR_CANDIDATES if d and os.path.isdir(d)), None)
report_data, RUN_DIR = load_report()
if report_data["accuracy"] is not None:
    TEST_ACCURACY = round(report_data["accuracy"], 2)       # keep the hero number in sync with the report
valid_files = {name for files in images_by_label.values() for name in files}
predict_lock = threading.Lock()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def prepare_image(file_storage):
    """Same preprocessing as training: RGB -> 224x224 -> ResNet50 preprocess_input."""
    img = Image.open(file_storage.stream)
    img = ImageOps.exif_transpose(img).convert("RGB")          # fixes rotated phone photos
    arr = np.array(img.resize(IMAGE_SIZE), dtype=np.float32)[None, ...]
    return preprocess_input(arr)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    return render_template(
        "index.html",
        n_classes=len(class_names),
        max_mb=MAX_UPLOAD_MB,
        test_accuracy=TEST_ACCURACY,
        model_label=MODEL_LABEL,
        gallery_ready=bool(images_by_label and TRAIN_IMG_DIR),
        info=MODEL_INFO,
        n_predictions=len(pred_rows),
        pred_ready=bool(pred_rows),
        report_ready=bool(report_data["classes"]),
    )


@app.route("/api/species")
def species():
    return jsonify(species=sorted(class_names))


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify(error="No image was selected."), 400

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXT:
        return jsonify(error="Unsupported file type. Use a JPG, PNG, WEBP or BMP image."), 400

    try:
        batch = prepare_image(file)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify(error="This file could not be read as an image. Try a different file."), 400

    try:
        started = time.perf_counter()
        with predict_lock:
            probs = model.predict(batch, verbose=0)[0]
        elapsed_ms = int((time.perf_counter() - started) * 1000)
    except Exception:                                           # noqa: BLE001
        log.exception("Prediction failed")
        return jsonify(error="The model could not process this image. Please try again."), 500

    top = np.argsort(probs)[::-1][:TOP_K]
    return jsonify(
        predictions=[
            {"label": class_names[i], "confidence": round(float(probs[i]) * 100, 2)} for i in top
        ],
        inference_ms=elapsed_ms,
    )


@app.route("/api/gallery")
def gallery():
    if not images_by_label or TRAIN_IMG_DIR is None:
        return jsonify(error="Sample photos are not available. Put the dataset 'train' folder and "
                             "Training_set.csv next to app.py, or set the TRAIN_DIR and TRAIN_CSV "
                             "environment variables."), 503
    name = request.args.get("species", "")
    files = images_by_label.get(name)
    if not files:
        return jsonify(error="Unknown species."), 404
    files = [f for f in files if os.path.isfile(os.path.join(TRAIN_IMG_DIR, f))]
    random.Random(name).shuffle(files)             # stable, varied order per species
    return jsonify(
        species=name,
        total=len(files),
        minimum=GALLERY_MIN_PHOTOS,
        images=[{"thumb": f"/img/{f}?w=360", "full": f"/img/{f}?w=1200"} for f in files],
    )


def serve_resized(src_dir, filename, prefix):
    """Resize + cache a photo as JPEG and send it. Cache name includes a prefix per source folder."""
    width = max(120, min(request.args.get("w", default=360, type=int), 1600))
    src = os.path.join(src_dir, filename)
    if not os.path.isfile(src):
        abort(404)
    os.makedirs(THUMB_DIR, exist_ok=True)
    dst = os.path.join(THUMB_DIR, f"{prefix}{width}_{os.path.splitext(filename)[0]}.jpg")
    if not os.path.isfile(dst):
        tmp = f"{dst}.{threading.get_ident()}.tmp"
        try:
            with Image.open(src) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((width, width))
                im.save(tmp, "JPEG", quality=84, optimize=True)
            os.replace(tmp, dst)
        except (OSError, UnidentifiedImageError):
            abort(404)
    return send_file(dst, mimetype="image/jpeg", max_age=86400)


@app.route("/img/<filename>")
def dataset_image(filename):
    """Serve a resized, cached copy of a dataset photo (only files listed in Training_set.csv)."""
    if TRAIN_IMG_DIR is None or filename not in valid_files:
        abort(404)
    return serve_resized(TRAIN_IMG_DIR, filename, "")


@app.route("/test-img/<filename>")
def test_image(filename):
    """Serve a resized copy of a test photo (only files listed in predictions_resnet50.csv)."""
    if TEST_IMG_DIR is None or filename not in pred_files:
        abort(404)
    return serve_resized(TEST_IMG_DIR, filename, "t")


# ---- ResNet50 predictions browser ----------------------------------------- #
@app.route("/api/predictions/summary")
def predictions_summary():
    if not pred_rows:
        return jsonify(error="predictions_resnet50.csv was not found. Put it next to app.py "
                             "or set the PRED_CSV environment variable."), 503
    confs = sorted(r["confidence"] for r in pred_rows)
    n = len(confs)
    counts = {"high": 0, "mid": 0, "low": 0}
    per_species = {}
    for r in pred_rows:
        counts[r["level"]] += 1
        per_species[r["label"]] = per_species.get(r["label"], 0) + 1
    return jsonify(
        total=n,
        mean=round(sum(confs) / n, 2),
        median=round(confs[n // 2], 2),
        minimum=confs[0],
        levels=counts,
        images=TEST_IMG_DIR is not None,
        species=[{"label": k, "count": v} for k, v in sorted(per_species.items())],
    )


@app.route("/api/predictions")
def predictions_list():
    if not pred_rows:
        return jsonify(error="predictions_resnet50.csv was not found."), 503
    q = request.args.get("q", "").strip().lower()
    species_f = request.args.get("species", "")
    level = request.args.get("level", "")
    sort = request.args.get("sort", "file")
    offset = max(0, request.args.get("offset", default=0, type=int))
    limit = max(1, min(request.args.get("limit", default=PRED_PAGE_SIZE, type=int), 100))

    rows = pred_rows
    if q:
        rows = [r for r in rows if q in r["file"].lower() or q in r["label"].lower()]
    if species_f:
        rows = [r for r in rows if r["label"] == species_f]
    if level in ("high", "mid", "low"):
        rows = [r for r in rows if r["level"] == level]
    if sort == "conf_asc":
        rows = sorted(rows, key=lambda r: (r["confidence"], natural_key(r["file"])))
    elif sort == "conf_desc":
        rows = sorted(rows, key=lambda r: (-r["confidence"], natural_key(r["file"])))
    elif sort == "species":
        rows = sorted(rows, key=lambda r: (r["label"], natural_key(r["file"])))

    page = rows[offset:offset + limit]
    has_img = TEST_IMG_DIR is not None
    return jsonify(
        total=len(rows),
        offset=offset,
        items=[{**r,
                "thumb": f"/test-img/{r['file']}?w=360" if has_img else None,
                "full": f"/test-img/{r['file']}?w=1200" if has_img else None} for r in page],
    )


@app.route("/predictions.csv")
def predictions_download():
    if PRED_PATH is None:
        abort(404)
    return send_file(PRED_PATH, mimetype="text/csv", as_attachment=True,
                     download_name="predictions_resnet50.csv")


# ---- ResNet50 training results --------------------------------------------- #
@app.route("/api/report")
def report():
    if not report_data["classes"]:
        return jsonify(error="classification_report.txt was not found in the run folder. "
                             "Set the RUN_DIR environment variable if it is somewhere else."), 503
    available = {k: bool(RUN_DIR and os.path.isfile(os.path.join(RUN_DIR, fn)))
                 for k, fn in RUN_IMAGES.items()}
    return jsonify(**report_data, charts=available, info=MODEL_INFO)


@app.route("/run-img/<key>")
def run_image(key):
    fn = RUN_IMAGES.get(key)
    path = os.path.join(RUN_DIR, fn) if fn and RUN_DIR else None
    if not path or not os.path.isfile(path):
        abort(404)
    return send_file(path, mimetype="image/png", max_age=3600)


@app.route("/health")
def health():
    return jsonify(status="ok", classes=len(class_names))


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"The image is larger than {MAX_UPLOAD_MB} MB."), 413


def print_banner(url, n_species):
    """Print a colourful start-up banner so the link is easy to spot."""
    use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    if use_color and os.name == "nt":
        os.system("")                      # enables ANSI colours in the Windows terminal

    def c(code, text):
        return f"\033[{code}m{text}\033[0m" if use_color else text

    GREEN, CYAN, DIM = "1;32", "1;36", "2"
    LINK = "1;30;103"                      # black bold text on bright yellow. Try 106 for cyan, 102 for green.

    bar = "=" * 58
    print()
    print(c(GREEN, bar))
    print(c(GREEN, "  WingID is running"))
    print(c(CYAN, f"  Model ready: {n_species} species"))
    print()
    print("  Open this link in your browser:")
    print()
    print("      " + c(LINK, f"  {url}  "))
    print()
    print(c(DIM, "  Press Ctrl+C to stop the server"))
    print(c(GREEN, bar))
    print()


if __name__ == "__main__":
    from flask import cli
    cli.show_server_banner = lambda *args, **kwargs: None      # hides "Serving Flask app" banner

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 5000))
    url = f"http://127.0.0.1:{port}" if host in ("0.0.0.0", "127.0.0.1", "localhost") else f"http://{host}:{port}"
    print_banner(url, len(class_names))

    # Opens the page in your default browser. Set OPEN_BROWSER=0 to turn this off.
    if os.environ.get("OPEN_BROWSER", "1") != "0":
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()

    # debug=False on purpose: the reloader would load the model twice.
    app.run(host=host, port=port, debug=False, threaded=True)
