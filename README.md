# Deep Reinforcement Learning for Improving Image Classification Accuracy (ECE 2026)

An RL agent moves/shrinks a square observation window over an image; a frozen CNN classifies the crop and its
confidence gives the reward. Three agents are implemented on the same Gymnasium environment: **DQN**, **REINFORCE**,
**Deep SARSA**. Four configurations are compared: baseline CNN on whole images, and the CNN on regions chosen by each agent
(plus an untrained random-policy control).

> **Status of results.** This repository was built and verified in a sandbox with 1 CPU, no GPU, and no access to Kaggle.
> The real Intel dataset was therefore **not** used: everything in `results/smoke/` comes from a *synthetic* stand-in dataset
> and is a pipeline check, **not** a scientific result. Run the full pipeline on the real data (below) to get real numbers.
>
> Evaluation protocol: the environment does not use ground-truth labels to calculate rewards or choose regions during validation/testing. Labels are accessed only after each rollout for offline metrics.

## Frontend: Image Classification Lab (Streamlit)
A dark, Focoos-style dashboard lives in `app/`. It imports the backend packages directly (no separate API server), runs the real
checkpoints on CPU for the **Try Model** page, and reads the saved `results/` files for every chart. It never trains and never writes to
`results/` or `checkpoints/`. The dataset folder is **not** needed to run it.

```
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/streamlit_app.py        # then open http://localhost:8501
```
Or simply run `.\run_frontend.ps1`. Full instructions, architecture and troubleshooting: **[FRONTEND_SETUP.md](FRONTEND_SETUP.md)**.
Frontend tests: `python -m pytest tests/test_frontend.py -q`.

## 1. Dataset setup
```
pip install kagglehub
python data/download_dataset.py          # downloads puneet6060/intel-image-classification, links to data/intel
```
Or place the unzipped Kaggle folders under `data/intel/` (`seg_train/seg_train/<class>/`, `seg_test/seg_test/<class>/`, `seg_pred/seg_pred/`).
The code *inspects* the tree (nested folders are handled). `seg_test` is labelled and kept untouched as the test set;
`seg_pred` is unlabelled and is never scored. Validation = stratified 15% of `seg_train`. Change the root in `configs/config.yaml` (`data.root`).

## 2. Installation
Windows PowerShell:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Linux / macOS:
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
GPU: install the CUDA build of PyTorch from pytorch.org first; the code uses CUDA automatically (`device: auto`).

## 3. Run
Full workflow (baseline -> 3 agents -> evaluation, plots, CSVs):
```
python main.py
```
Individual steps:
```
python -m training.train_classifier            # baseline CNN  -> checkpoints/baseline.pt
python -m training.train_dqn [--seed 1] [--resume]
python -m training.train_reinforce
python -m training.train_sarsa
python train_all.py [--resume] [--skip-baseline]   # everything above, for all seeds in config
python evaluate_all.py [--split test|val]          # metrics CSVs + all PNG graphs
python -m evaluation.ablation --algo dqn --param agent.gamma --values 0.8 0.95 0.99
```
Smoke test on synthetic data (minutes on CPU, **not** real results): `python main.py --smoke`
Tests: `python -m pytest -q`

Outputs: `results/graphs/*.png`, `results/metrics/*.csv` (summary, per-class, confusion matrices, ablations),
`results/predictions/`, `results/logs/`, `checkpoints/`.

## 4. Loading checkpoints
```python
import torch
from utils import load_config; from agents.dqn import DQNAgent
cfg = load_config(); agent = DQNAgent(cfg, torch.device("cpu")); agent.load("checkpoints/dqn_seed42_best.pt")
from classifiers.cnn import load_classifier; clf = load_classifier("checkpoints/baseline.pt")
```

## 5. Structure
`agents/` DQN, REINFORCE, SARSA, networks, random control | `classifiers/` dataset, CNN, trainer | `environment/` env, window geometry, reward |
`training/` CLI trainers + shared loop | `evaluation/` metrics, evaluation, comparison, ablation | `visualization/` plots |
`configs/` config.yaml, smoke.yaml | `documentation/` report, slides, methodology, architecture | `tests/` pytest suite.

## 6. Hardware
Smoke test: any CPU, ~4 GB RAM. Full run: GPU strongly recommended (ResNet18 on ~14k images, 224x224; every RL step is one classifier
forward pass). Reduce `classifier.batch_size`, `agent.episodes`, or `data.max_per_class` on small machines. Mixed precision is used on CUDA.

## 7. Troubleshooting
- *FileNotFoundError: Dataset root* -> check `data.root`; see section 1.
- *Baseline checkpoint not found* -> run `python -m training.train_classifier` first.
- *Pretrained weights cannot be downloaded* -> the code logs a warning and falls back to random initialisation (lower accuracy); set `classifier.pretrained: false` to silence.
- Out of memory -> lower `batch_size`, `agent.buffer_size`; set `data.num_workers: 0`.
