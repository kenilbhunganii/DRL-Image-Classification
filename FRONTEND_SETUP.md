# Image Classification Lab: frontend setup (Windows PowerShell)

A Streamlit dashboard for the existing "Deep RL for Improving Image Classification" project.
It never trains anything and never writes to `results/` or `checkpoints/`.

## 1. How frontend and backend work together

There is **one process and no API server.** Streamlit imports the existing backend packages directly:

```
Browser  <->  Streamlit (app/)  ->  app/services/model_service.py  ->  classifiers/, agents/, environment/, utils.py
                                 ->  app/services/metrics_service.py   ->  results/*/test_metrics.json
                                 ->  app/services/analytics_service.py ->  results/logs/*.csv, training.log
```

| Model | What the frontend calls (all existing backend code) |
|---|---|
| Baseline ResNet18 | `classifiers.cnn.load_classifier` + `Classifier.predict_proba` on the whole image resized to 224×224 (same as `evaluate_baseline`) |
| DQN / REINFORCE / SARSA | `agents.*.load(checkpoints/*_seed42_best.pt)`, then a greedy rollout in `environment.image_env.ImageRegionEnv(training=False)` (same as `evaluate_agent`); prediction = classifier on the best window |

Models load lazily on first use and are cached with `st.cache_resource`. Everything runs on CPU. The uploaded image is passed to the
backend in memory. No label is used (the env runs label-free in evaluation mode).
Charts and cards read only the saved result files; missing files give a readable notice, never made-up numbers.

## 2. Run it

Open **PowerShell** and go to the folder you extracted (the one containing `app`, `checkpoints`, `results`, `requirements.txt`):

```powershell
cd "C:\path\to\Image-Classification"
```

**A. You already have the project's `.venv`** (copy it into this folder, or extract the ZIP over your existing project folder):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt          # only adds streamlit and plotly; torch etc. are already there
streamlit run app/streamlit_app.py
```

**B. No `.venv` yet** (Python 3.12):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

If PowerShell refuses to run `Activate.ps1`: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then retry.
Shortcut for either case once the `.venv` exists: `.\run_frontend.ps1` (optional `-Port 8502`).

- **URL:** http://localhost:8501 (opens automatically; otherwise paste it into a browser).
- **Terminals:** one is enough. There is no separate backend to start.
- **Stop:** press `Ctrl+C` in that PowerShell window, then `deactivate` if you want to leave the venv.
- The dataset folder `data/intel` is **not** needed.

## 3. Pages

Overview · Try Model · Model Comparison · Class Performance · RL Analytics · About Project.
On *Try Model*: upload an image, pick a model, press **Predict**. You get the class, confidence, probabilities, inference time, the original image next to the
selected region (RL models), a downloadable annotated PNG, and the prediction JSON. RL models make several classifier passes, so they are slower than the baseline, and the first
prediction also loads the model.
This is image classification, so no bounding boxes or object detections are drawn. The frame shown for RL models is the window the agent actually selected.

## 4. Files

Created: `app/` (`streamlit_app.py`, `bootstrap.py`, `_common.py`, `views/*.py`, `services/*.py`, `components/*.py`), `.streamlit/config.toml`,
`run_frontend.ps1`, `FRONTEND_SETUP.md`, `tests/test_frontend.py`.
Modified: `requirements.txt` (added `streamlit>=1.50`, `plotly>=5.20`), `README.md` (added a frontend section). No other existing file was changed.

## 5. Tests

```powershell
python -m pytest tests/test_frontend.py -q
```
Runs real inference with the checkpoints on a synthetic image for all four models, compares frontend output with `evaluate_baseline`/`evaluate_agent`,
checks the saved metrics and logs, and renders every page. It does not retrain or write results.
Note: the original `tests/` suite needs `data/make_synthetic.py`, which was not in the supplied ZIP, so those tests error with `No module named 'make_synthetic'`
(unrelated to the frontend).

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` is not recognized | The venv is not active, or run `python -m streamlit run app/streamlit_app.py` |
| `ModuleNotFoundError: streamlit/plotly` | `pip install -r requirements.txt` inside the activated venv |
| `ModuleNotFoundError: agents/classifiers/...` | Run from the project root (the folder containing `app/`) |
| Sidebar shows "Setup incomplete" / red note on a model | A checkpoint or results file is missing; the message names it. Keep `checkpoints/` and `results/` as shipped |
| `Port 8501 is already in use` | `streamlit run app/streamlit_app.py --server.port 8502` |
| Torch DLL error on Windows (`c10.dll`) | Install the Microsoft Visual C++ Redistributable (x64), then reopen PowerShell |
| First prediction takes a while | Model loading plus CPU inference; later runs reuse the cached model. DQN is the slowest (about 5–7 classifier passes) |
| "Could not be read as an image" | Use JPG/PNG/BMP/WEBP of at least 32 px per side. Photos over 1024 px are downscaled first |
| Edited code does not refresh | Auto-reload is off (avoids scanning checkpoints); press `R` in the browser or restart |
| Layout looks off | Use a current Chrome/Edge/Firefox at 100% zoom; the design targets desktop widths |
