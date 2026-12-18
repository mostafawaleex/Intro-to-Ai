import os
import json
import time
import zlib
import base64
import shutil
from collections import Counter
import numpy as np
from flask import Flask, render_template, request, jsonify
import prepare_and_charts as pac

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_PATH = getattr(pac, "BUNDLE_PATH", os.path.join(BASE_DIR, "model_bundle.json"))
CHARTS_DIR = getattr(pac, "CHARTS_DIR", os.path.join(BASE_DIR, "static", "charts"))
FEATURE_COLS = getattr(
    pac,
    "FEATURE_COLS",
    [
        "area",
        "bedrooms",
        "bathrooms",
        "stories",
        "parking",
        "mainroad",
        "prefarea",
        "airconditioning",
        "furnishingstatus",
    ],
)
build_dummy_or_csv_bundle = pac.build_dummy_or_csv_bundle
generate_charts = pac.generate_charts
generate_live_chart = pac.generate_live_chart
clean_num = pac.clean_num
find_csv_file = getattr(pac, "find_csv_file", lambda: None)

TEMPLATE_SIGNATURE = "KNN_INTERACTIVE_V7_NOTEBOOK"

CELL_META = [
    ("Load Dataset (Colab Drive / Local CSV Upload)", "cleaning"),
    ("Full Pipeline: Clean Price/Text, IQR Outlier Capping, Impute, Encode, StandardScaler & EDA", "cleaning"),
    ("Cast Price & Area Columns to Numeric", "cleaning"),
    ("Encode Binary Yes/No Columns to 1/0", "cleaning"),
    ("Configure Seaborn Whitegrid Style", "eda"),
    ("Price Distribution Histogram with KDE", "eda"),
    ("Price Boxplot", "eda"),
    ("Summary Statistics for Area and Price (.describe)", "eda"),
    ("Area vs. Price Scatter Plot (in Millions)", "eda"),
    ("Average Price by Number of Bedrooms", "eda"),
    ("Average Price Across Binary Features (mainroad, airconditioning, prefarea)", "eda"),
    ("Correlation Matrix Heatmap", "eda"),
    ("Create 1/3 & 2/3 Quantile Price Classes (cheap, medium, expensive)", "cleaning"),
    ("From-Scratch CustomKNNClassifier (Euclidean & Manhattan)", "scratch"),
    ("Classifier K-Sweep (k = 3..11): Custom Scratch vs. Scikit-Learn Agreement", "eval"),
    ("Final Custom KNN Classifier Evaluation & Confusion Matrix (k = 5)", "eval"),
    ("KNN Classification Confusion Matrix Heatmap", "eval"),
    ("KNN Regression vs. KNN Classification Metrics Comparison (k = 5)", "eval"),
    ("Classification vs. Regression Conceptual Comparison Table", "eval"),
]

EXTRA_META = [
    ("NEW Rubric Overview: From-Scratch Regression, Overfitting/Underfitting & Distance Metrics", "scratch"),
    ("From-Scratch CustomKNNRegressor + K=1..45 Train/Test & Euclidean/Manhattan Sweep", "scratch"),
    ("3-Panel Comparison Plot: Overfitting Curve, Distance Metrics & Scratch vs. Scikit-Learn", "eval"),
]

# Built-in fallback snapshot of the team's 19-cell 'AI project code.ipynb' (+ 3 rubric cells)
# so Step 7 works out-of-the-box even if the .ipynb file hasn't been copied into this folder yet.
EMBEDDED_ORIG_NB_B64 = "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"
EMBEDDED_EXTRA_NB_B64 = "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"

app = Flask(__name__)


def ensure_latest_template():
    """Auto-syncs templates/index.html if the user dropped a browser-renamed index*.html in root or templates/."""
    tpl_dir = os.path.join(BASE_DIR, "templates")
    os.makedirs(tpl_dir, exist_ok=True)
    target_tpl = os.path.join(tpl_dir, "index.html")

    if os.path.exists(target_tpl):
        try:
            with open(target_tpl, "r", encoding="utf-8") as f:
                if TEMPLATE_SIGNATURE in f.read():
                    return
        except Exception:
            pass

    candidates = []
    for folder in (tpl_dir, BASE_DIR):
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            if not fname.lower().endswith(".html"):
                continue
            fpath = os.path.join(folder, fname)
            if os.path.abspath(fpath) == os.path.abspath(target_tpl):
                continue
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    if TEMPLATE_SIGNATURE in f.read():
                        candidates.append((os.path.getmtime(fpath), fpath))
            except Exception:
                continue

    if candidates:
        candidates.sort(reverse=True)
        newest_html = candidates[0][1]
        try:
            shutil.copyfile(newest_html, target_tpl)
            print(f"[OK] Auto-synced interactive template from '{os.path.basename(newest_html)}' -> templates/index.html")
        except Exception:
            pass


def load_project_bundle():
    need_rebuild = not os.path.exists(BUNDLE_PATH)
    bundle = None

    if not need_rebuild:
        try:
            with open(BUNDLE_PATH, "r", encoding="utf-8") as f:
                bundle = json.load(f)
            csv_found = find_csv_file() is not None
            if csv_found and (bundle.get("is_mock", True) or bundle.get("feature_names") != FEATURE_COLS):
                need_rebuild = True
        except Exception:
            need_rebuild = True

    if need_rebuild:
        bundle = build_dummy_or_csv_bundle()
        generate_charts(bundle)
    else:
        expected_chart = os.path.join(CHARTS_DIR, "1_overfitting_underfitting.png")
        if not os.path.exists(expected_chart):
            generate_charts(bundle)

    return bundle


def _parse_ipynb_cells(cells_list, start_num=1, meta_list=None):
    parsed = []
    for idx, c in enumerate(cells_list):
        num = start_num + idx
        ctype = c.get("cell_type", "code")
        src_raw = c.get("source", [])
        src = "".join(src_raw) if isinstance(src_raw, list) else str(src_raw)
        exec_count = c.get("execution_count")
        out_texts = []
        out_htmls = []
        out_imgs = []

        for o in c.get("outputs", []):
            otype = o.get("output_type")
            if otype == "stream":
                t_raw = o.get("text", [])
                txt = "".join(t_raw) if isinstance(t_raw, list) else str(t_raw)
                if "Upload widget is only available" not in txt:
                    out_texts.append(txt.rstrip())
            elif otype in ("execute_result", "display_data"):
                data = o.get("data", {})
                if "image/png" in data:
                    ib = data["image/png"]
                    ib_str = "".join(ib) if isinstance(ib, list) else str(ib)
                    out_imgs.append(ib_str.strip())
                if "text/html" in data:
                    hr = data["text/html"]
                    ht = "".join(hr) if isinstance(hr, list) else str(hr)
                    if "<table" in ht and "<script" not in ht:
                        out_htmls.append(ht)
                elif "text/plain" in data:
                    pr = data["text/plain"]
                    pt = "".join(pr) if isinstance(pr, list) else str(pr)
                    if not pt.startswith("<Figure size") and "<IPython.core.display.HTML" not in pt:
                        out_texts.append(pt.rstrip())

        if meta_list and idx < len(meta_list):
            title, tag = meta_list[idx]
        else:
            first_ln = src.strip().splitlines()[0][:68] if src.strip() else f"Cell {num}"
            title = first_ln.lstrip("# ").strip() or f"Cell {num}"
            tag = "scratch" if "CustomKNN" in src else "eval"

        parsed.append(
            {
                "num": num,
                "title": title,
                "tag": tag,
                "cell_type": ctype,
                "execution_count": exec_count,
                "source": src,
                "text_output": "\n".join([t for t in out_texts if t]),
                "html_output": "\n".join(out_htmls),
                "images": out_imgs,
            }
        )
    return parsed


def load_notebook_viewer_data():
    """Loads 'AI project code.ipynb' from disk if present, else uses built-in 19-cell snapshot."""
    orig_cells = None
    extra_cells = json.loads(zlib.decompress(base64.b64decode(EMBEDDED_EXTRA_NB_B64)).decode("utf-8"))
    nb_filename = "AI project code.ipynb"
    loaded_from_disk = False

    search_dirs = [BASE_DIR, os.path.dirname(BASE_DIR)]
    preferred_names = ["AI project code.ipynb", "AI_project_code_complete.ipynb"]

    found_path = None
    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        for pname in preferred_names:
            candidate = os.path.join(d, pname)
            if os.path.exists(candidate):
                found_path = candidate
                break
        if found_path:
            break
        for fname in os.listdir(d):
            if fname.lower().endswith(".ipynb"):
                found_path = os.path.join(d, fname)
                break
        if found_path:
            break

    if found_path:
        try:
            with open(found_path, "r", encoding="utf-8") as f:
                nb_json = json.load(f)
            all_cells = nb_json.get("cells", [])
            if os.path.basename(found_path) == "AI_project_code_complete.ipynb" and len(all_cells) > 19:
                orig_cells = _parse_ipynb_cells(all_cells[:19], start_num=1, meta_list=CELL_META)
                extra_cells = _parse_ipynb_cells(all_cells[19:], start_num=20, meta_list=EXTRA_META)
            else:
                orig_cells = _parse_ipynb_cells(all_cells, start_num=1, meta_list=CELL_META)
                nb_filename = os.path.basename(found_path)
            loaded_from_disk = True
        except Exception:
            orig_cells = None

    if orig_cells is None:
        orig_cells = json.loads(zlib.decompress(base64.b64decode(EMBEDDED_ORIG_NB_B64)).decode("utf-8"))

    # Also read local Python scripts so the user can display GUI/engine code in Step 7 if asked
    py_files = []
    for script_name, desc in [
        ("prepare_and_charts.py", "Data cleaning, StandardScaler, from-scratch KNN & chart builder"),
        ("app.py", "Flask web server, live KNN prediction engine & notebook viewer"),
    ]:
        spath = os.path.join(BASE_DIR, script_name)
        if os.path.exists(spath):
            try:
                with open(spath, "r", encoding="utf-8") as sf:
                    py_files.append({"name": script_name, "desc": desc, "source": sf.read()})
            except Exception:
                pass

    return {
        "notebook_name": nb_filename,
        "loaded_from_disk": loaded_from_disk,
        "orig_cells": orig_cells,
        "extra_cells": extra_cells,
        "py_files": py_files,
    }


def compute_knn_prediction(bundle, raw_vec, k_req, metric_req, is_baseline=False):
    X_train_scaled = np.asarray(bundle["X_train_scaled"], dtype=float)
    X_train_raw = bundle["X_train_raw"]
    y_train_price = np.asarray(bundle["y_train_price"], dtype=float)
    y_train_class = bundle["y_train_class"]

    selected_k = max(1, min(int(k_req), len(X_train_scaled)))
    metric_clean = str(metric_req).strip().lower()
    selected_metric = metric_clean if metric_clean in ("euclidean", "manhattan") else "euclidean"

    center = np.asarray(bundle["scaler_center"], dtype=float)
    scale = np.asarray(bundle["scaler_scale"], dtype=float)
    scale = np.where(scale == 0, 1.0, scale)

    user_arr = np.asarray(raw_vec, dtype=float)
    user_scaled = (user_arr - center) / scale

    diff = X_train_scaled - user_scaled
    if selected_metric == "manhattan":
        dists = np.sum(np.abs(diff), axis=1)
    else:
        dists = np.sqrt(np.sum(diff ** 2, axis=1))

    nearest_idx = np.argsort(dists)[:selected_k]
    est_price = float(np.mean(y_train_price[nearest_idx]))

    neighbour_tiers = [str(y_train_class[idx]) for idx in nearest_idx]
    vote_counts = Counter(neighbour_tiers)
    est_category = vote_counts.most_common(1)[0][0]

    similar_apartments = []
    for rank_num, idx in enumerate(nearest_idx, start=1):
        similar_apartments.append(
            {
                "rank": rank_num,
                "features": [clean_num(v) for v in X_train_raw[idx]],
                "price": round(float(y_train_price[idx]), 2),
                "category": str(y_train_class[idx]),
                "distance": round(float(dists[idx]), 4),
            }
        )

    prediction = {
        "price": round(est_price, 2),
        "category": est_category,
        "k": selected_k,
        "metric": selected_metric,
        "votes": dict(vote_counts),
        "is_baseline": is_baseline,
    }
    return prediction, similar_apartments, selected_k, selected_metric


ensure_latest_template()
BUNDLE = load_project_bundle()


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Live AJAX endpoint for instant interactive chart updates without page reload."""
    global BUNDLE
    try:
        payload = request.get_json(silent=True) or request.form
        feature_names = BUNDLE["feature_names"]
        raw_vec = []
        cleaned_inputs = {}
        for fname in feature_names:
            val_raw = str(payload.get(fname, "")).strip()
            if val_raw == "":
                raise ValueError(f"Missing value for '{fname}'.")
            fval = float(val_raw)
            if not np.isfinite(fval):
                raise ValueError(f"Invalid number for '{fname}'.")
            raw_vec.append(fval)
            cleaned_inputs[fname] = clean_num(fval)

        k_req = int(float(payload.get("k_value", BUNDLE["best_k"])))
        metric_req = payload.get("metric", "euclidean")

        prediction, similar_apartments, selected_k, selected_metric = compute_knn_prediction(
            BUNDLE, raw_vec, k_req, metric_req, is_baseline=False
        )
        # Keep PNGs in static/charts/ updated in sync as well
        generate_live_chart(similar_apartments, prediction["price"], selected_k, selected_metric)
        generate_charts(BUNDLE, selected_k=selected_k)

        return jsonify(
            {
                "ok": True,
                "prediction": prediction,
                "similar_apartments": similar_apartments,
                "user_inputs": cleaned_inputs,
                "selected_k": selected_k,
                "selected_metric": selected_metric,
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/", methods=["GET", "POST"])
def index():
    global BUNDLE
    ensure_latest_template()
    if BUNDLE.get("is_mock", True) and find_csv_file() is not None:
        BUNDLE = build_dummy_or_csv_bundle()
        generate_charts(BUNDLE)

    feature_names = BUNDLE["feature_names"]
    user_inputs = dict(BUNDLE["feature_defaults"])
    selected_k = int(BUNDLE["best_k"])
    selected_metric = "euclidean"
    error_msg = None
    chart_version = time.time_ns()

    if request.method == "POST":
        try:
            raw_vec = []
            for fname in feature_names:
                val_str = request.form.get(fname, "").strip()
                if val_str == "":
                    raise ValueError(f"Missing value for '{fname}'.")
                fval = float(val_str)
                if not np.isfinite(fval):
                    raise ValueError(f"Invalid number for '{fname}'.")
                user_inputs[fname] = clean_num(fval)
                raw_vec.append(fval)

            k_raw = int(float(request.form.get("k_value", BUNDLE["best_k"])))
            metric_raw = request.form.get("metric", "euclidean")

            prediction, similar_apartments, selected_k, selected_metric = compute_knn_prediction(
                BUNDLE, raw_vec, k_raw, metric_raw, is_baseline=False
            )
            generate_live_chart(similar_apartments, prediction["price"], selected_k, selected_metric)
            generate_charts(BUNDLE, selected_k=selected_k)
            chart_version = time.time_ns()
        except ValueError as ve:
            error_msg = str(ve)
            default_vec = [float(BUNDLE["feature_defaults"][f]) for f in feature_names]
            prediction, similar_apartments, _, _ = compute_knn_prediction(
                BUNDLE, default_vec, selected_k, selected_metric, is_baseline=True
            )
        except Exception as exc:
            error_msg = f"Prediction error: {exc}"
            default_vec = [float(BUNDLE["feature_defaults"][f]) for f in feature_names]
            prediction, similar_apartments, _, _ = compute_knn_prediction(
                BUNDLE, default_vec, selected_k, selected_metric, is_baseline=True
            )
    else:
        # Compute baseline default prediction so the interactive Live Chart is ready immediately
        default_vec = [float(BUNDLE["feature_defaults"][f]) for f in feature_names]
        prediction, similar_apartments, selected_k, selected_metric = compute_knn_prediction(
            BUNDLE, default_vec, selected_k, selected_metric, is_baseline=True
        )

    notebook_data = load_notebook_viewer_data()

    return render_template(
        "index.html",
        feature_names=feature_names,
        user_inputs=user_inputs,
        selected_k=selected_k,
        selected_metric=selected_metric,
        best_k=BUNDLE["best_k"],
        dataset_rows=BUNDLE.get("dataset_rows", 545),
        tier_cutoffs=BUNDLE.get("tier_cutoffs", []),
        metrics=BUNDLE["metrics"],
        is_mock=BUNDLE.get("is_mock", False),
        prediction=prediction,
        similar_apartments=similar_apartments,
        notebook_data=notebook_data,
        error_msg=error_msg,
        chart_version=chart_version,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
