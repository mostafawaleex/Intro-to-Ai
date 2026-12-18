import os
import json
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
V7_SIGNATURE = "KNN_INTERACTIVE_V7_NOTEBOOK"
STATIC_SIGNATURE = "KNN_GITHUB_PAGES_STATIC_V7"


def auto_sync_v7_files():
    """If browser renamed downloaded files (e.g. app_2.py, index_3.html), sync them automatically."""
    tpl_dir = os.path.join(BASE_DIR, "templates")
    os.makedirs(tpl_dir, exist_ok=True)
    target_tpl = os.path.join(tpl_dir, "index.html")
    target_app = os.path.join(BASE_DIR, "app.py")

    # 1. Ensure templates/index.html has V7_SIGNATURE
    tpl_ok = False
    if os.path.exists(target_tpl):
        with open(target_tpl, "r", encoding="utf-8") as f:
            tpl_ok = V7_SIGNATURE in f.read()

    if not tpl_ok:
        html_candidates = []
        for folder in (tpl_dir, BASE_DIR):
            if not os.path.isdir(folder):
                continue
            for fname in os.listdir(folder):
                if fname.lower().endswith(".html"):
                    fpath = os.path.join(folder, fname)
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            txt = f.read()
                        if V7_SIGNATURE in txt:
                            html_candidates.append((os.path.getmtime(fpath), fpath))
                    except Exception:
                        continue
        if html_candidates:
            html_candidates.sort(reverse=True)
            shutil.copyfile(html_candidates[0][1], target_tpl)
            print(f"[SYNC] Copied '{os.path.basename(html_candidates[0][1])}' -> templates/index.html")

    # 2. Ensure app.py has V7_SIGNATURE
    app_ok = False
    if os.path.exists(target_app):
        with open(target_app, "r", encoding="utf-8") as f:
            app_ok = V7_SIGNATURE in f.read()

    if not app_ok:
        py_candidates = []
        for fname in os.listdir(BASE_DIR):
            if fname.lower().startswith("app") and fname.lower().endswith(".py") and fname != "app.py":
                fpath = os.path.join(BASE_DIR, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        txt = f.read()
                    if V7_SIGNATURE in txt:
                        py_candidates.append((os.path.getmtime(fpath), fpath))
                except Exception:
                    continue
        if py_candidates:
            py_candidates.sort(reverse=True)
            shutil.copyfile(py_candidates[0][1], target_app)
            print(f"[SYNC] Copied '{os.path.basename(py_candidates[0][1])}' -> app.py")


CLIENT_KNN_ENGINE_JS = r"""
<script>
/* =========================================================================
   STATIC BROWSER KNN ENGINE FOR GITHUB PAGES (0 Backend Dependencies)
   Intercepts /api/predict in the browser using exact StandardScaler + KNN
   ========================================================================= */
(function() {
  const BUNDLE_EL = document.getElementById('knn-training-bundle');
  if (!BUNDLE_EL) return;
  const TRAIN = JSON.parse(BUNDLE_EL.textContent);

  function cleanNumJS(v) {
    const f = Number(v);
    if (Number.isFinite(f) && Number.isInteger(f)) return f;
    return Math.round(f * 100) / 100;
  }

  function runBrowserKNN(payload) {
    const fnames = APP_DATA.feature_names || [];
    const rawVec = [];
    const cleanedInputs = {};

    for (const fn of fnames) {
      const rawStr = String(payload[fn] ?? '').trim();
      if (rawStr === '') throw new Error(`Missing value for '${fn}'.`);
      const fval = Number(rawStr);
      if (!Number.isFinite(fval)) throw new Error(`Invalid number for '${fn}'.`);
      rawVec.push(fval);
      cleanedInputs[fn] = cleanNumJS(fval);
    }

    const X_scaled = TRAIN.X_train_scaled;
    const X_raw = TRAIN.X_train_raw;
    const y_price = TRAIN.y_train_price;
    const y_class = TRAIN.y_train_class;
    const center = TRAIN.scaler_center;
    const scale = TRAIN.scaler_scale;
    const nRows = X_scaled.length;

    let kReq = parseInt(Number(payload.k_value ?? APP_DATA.best_k), 10);
    if (!Number.isFinite(kReq)) kReq = APP_DATA.best_k;
    const selectedK = Math.max(1, Math.min(kReq, nRows));

    const mRaw = String(payload.metric || 'euclidean').trim().toLowerCase();
    const selectedMetric = (mRaw === 'manhattan' || mRaw === 'euclidean') ? mRaw : 'euclidean';

    // 1. Standardize query vector using training mean & std: z = (x - center) / scale
    const userScaled = rawVec.map((val, j) => {
      const sc = scale[j] === 0 ? 1.0 : scale[j];
      return (val - center[j]) / sc;
    });

    // 2. Compute exact L2 (Euclidean) or L1 (Manhattan) distance to all training rows
    const dists = new Float64Array(nRows);
    for (let i = 0; i < nRows; i++) {
      const row = X_scaled[i];
      let acc = 0.0;
      if (selectedMetric === 'manhattan') {
        for (let j = 0; j < userScaled.length; j++) {
          acc += Math.abs(row[j] - userScaled[j]);
        }
        dists[i] = acc;
      } else {
        for (let j = 0; j < userScaled.length; j++) {
          const d = row[j] - userScaled[j];
          acc += d * d;
        }
        dists[i] = Math.sqrt(acc);
      }
    }

    // 3. argsort(:selectedK)
    const indices = Array.from({ length: nRows }, (_, idx) => idx);
    indices.sort((a, b) => (dists[a] - dists[b]) || (a - b));
    const nearestIdx = indices.slice(0, selectedK);

    // 4. Regression mean price & Classification majority vote (tie-broken by closest neighbour order)
    let priceSum = 0.0;
    const voteMap = new Map();
    for (const idx of nearestIdx) {
      priceSum += Number(y_price[idx]);
      const tier = String(y_class[idx]);
      voteMap.set(tier, (voteMap.get(tier) || 0) + 1);
    }
    const estPrice = priceSum / selectedK;

    let estCategory = 'Medium', bestCount = -1;
    const votesObj = {};
    for (const [tier, cnt] of voteMap.entries()) {
      votesObj[tier] = cnt;
      if (cnt > bestCount) {
        bestCount = cnt;
        estCategory = tier;
      }
    }

    const similarApartments = nearestIdx.map((idx, pos) => ({
      rank: pos + 1,
      features: X_raw[idx].map(cleanNumJS),
      price: Math.round(Number(y_price[idx]) * 100) / 100,
      category: String(y_class[idx]),
      distance: Math.round(dists[idx] * 10000) / 10000
    }));

    return {
      ok: true,
      prediction: {
        price: Math.round(estPrice * 100) / 100,
        category: estCategory,
        k: selectedK,
        metric: selectedMetric,
        votes: votesObj,
        is_baseline: false
      },
      similar_apartments: similarApartments,
      user_inputs: cleanedInputs,
      selected_k: selectedK,
      selected_metric: selectedMetric
    };
  }

  // Intercept fetch('/api/predict') so slider, dropdown, optimal-K button & form submit
  // all run 100% locally in the browser on GitHub Pages with 0 server calls!
  const origFetch = window.fetch ? window.fetch.bind(window) : null;
  window.fetch = async function(url, opts) {
    if (typeof url === 'string' && url.includes('/api/predict')) {
      try {
        const body = (opts && opts.body) ? JSON.parse(opts.body) : {};
        const out = runBrowserKNN(body);
        return {
          ok: true,
          status: 200,
          json: async () => out
        };
      } catch (err) {
        return {
          ok: false,
          status: 400,
          json: async () => ({ ok: false, error: err.message || String(err) })
        };
      }
    }
    return origFetch ? origFetch(url, opts) : Promise.reject(new Error('Network unavailable'));
  };

  const form = document.getElementById('knn-form');
  if (form) {
    form.setAttribute('action', '#model');
  }
})();
</script>
"""


def build_static_site():
    auto_sync_v7_files()

    import app as flask_module

    if not hasattr(flask_module, "load_notebook_viewer_data"):
        raise RuntimeError(
            "Please place the interactive app.py and templates/index.html in your project folder first."
        )

    # Refresh bundle if cleaned_data.csv was added
    if flask_module.BUNDLE.get("is_mock", True) and flask_module.find_csv_file() is not None:
        flask_module.BUNDLE = flask_module.build_dummy_or_csv_bundle()
        flask_module.generate_charts(flask_module.BUNDLE)

    bundle = flask_module.BUNDLE

    # Render HTML using Flask's test_client()
    if hasattr(flask_module.app, "test_client"):
        client = flask_module.app.test_client()
        resp = client.get("/")
        if resp.status_code != 200:
            raise RuntimeError(f"Flask render returned status {resp.status_code}")
        html = resp.get_data(as_text=True)
    else:
        html = flask_module.index()

    # Replace template signature so app.py never overwrites templates/index.html with the static root index.html
    html = html.replace(V7_SIGNATURE, STATIC_SIGNATURE)
    html = html.replace('action="/#model"', 'action="#model"')

    training_payload = {
        "scaler_center": bundle["scaler_center"],
        "scaler_scale": bundle["scaler_scale"],
        "X_train_raw": bundle["X_train_raw"],
        "X_train_scaled": bundle["X_train_scaled"],
        "y_train_price": bundle["y_train_price"],
        "y_train_class": bundle["y_train_class"],
    }
    bundle_script = (
        '<script id="knn-training-bundle" type="application/json">'
        + json.dumps(training_payload, separators=(",", ":"))
        + "</script>\n"
    )

    injection = bundle_script + CLIENT_KNN_ENGINE_JS + "\n</body>"
    if "</body>" in html:
        html = html.replace("</body>", injection, 1)
    else:
        html += "\n" + bundle_script + CLIENT_KNN_ENGINE_JS

    out_index = os.path.join(BASE_DIR, "index.html")
    with open(out_index, "w", encoding="utf-8") as f:
        f.write(html)

    # Create .nojekyll so GitHub Pages deploys raw static HTML immediately
    nojekyll_path = os.path.join(BASE_DIR, ".nojekyll")
    with open(nojekyll_path, "w", encoding="utf-8") as f:
        f.write("")

    size_kb = os.path.getsize(out_index) / 1024.0
    mode_label = (
        "DEMO FALLBACK (add cleaned_data.csv & re-run!)"
        if bundle.get("is_mock")
        else f"REAL DATASET ({bundle.get('dataset_rows', 545)} rows)"
    )
    print("=" * 68)
    print(f"[SUCCESS] Built GitHub Pages static app -> {out_index} ({size_kb:.1f} KB)")
    print(f"          Data Mode : {mode_label}")
    print(f"          Optimal K : {bundle['best_k']}")
    print("          Local Flask app (python app.py) ALSO remains intact!")
    print("=" * 68)


if __name__ == "__main__":
    build_static_site()
