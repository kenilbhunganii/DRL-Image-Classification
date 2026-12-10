# Test summary (executed 2026-12-07 in the build sandbox: 1 CPU, no GPU, no Kaggle access)

## Passed (executed)
- `python -m pytest -q` -> **26 passed, 0 failed** (tests/test_dataset.py, test_environment.py, test_agents.py, test_evaluation.py). Evidence: results/smoke/logs/pytest_summary.txt.
  Covers: layout discovery, stratified split + leakage check, label mapping, 224x224 preprocessing, missing-root error, observation shape, all six actions, window never leaves image,
  select/max-steps/no-improve/since-best termination, best-window tracking, label-free evaluation metric, reward terms, DQN update + target sync + epsilon-greedy, SARSA update and exact target value,
  REINFORCE returns + policy update, checkpoint save/load for all agents and the classifier, metric values, evaluation loop.
- `python -m compileall .` -> no syntax errors.
- Smoke executions on a SYNTHETIC dataset: `python -m training.train_classifier --smoke`, `python train_all.py --smoke --skip-baseline` (DQN, REINFORCE, SARSA, 200 episodes each), `python evaluate_all.py --smoke` (all CSVs and 14 PNG graphs), `python documentation/build_docs.py`.

## Not executed / unverified
- Anything on the real Intel Image Classification dataset (not reachable from the sandbox). Layout discovery was tested only on a synthetic copy of the Kaggle layout.
- ImageNet-pretrained ResNet18 path (weights not downloadable); only the random-init fallback and the `small` CNN were run. The ResNet18 architecture itself is only constructed in a unit test.
- CUDA / mixed-precision code path (no GPU).
- `python main.py --smoke` as a single command was not run end to end (its parts were run separately; `--help` works). `python main.py` on real data not run.
- Multi-seed runs and hyper-parameter sweeps (`evaluation/ablation.py` is implemented but was not run). `--resume` is implemented but not exercised by a test.
- Jupyter notebook not executed.
