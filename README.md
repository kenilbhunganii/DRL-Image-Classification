# Deep Reinforcement Learning for Improving Image Classification Accuracy

Experimental project comparing a full-image ResNet18 classifier with three deep reinforcement-learning region-selection agents: DQN, REINFORCE and Deep SARSA.

## Final experiment status

**Real Intel Image Classification experiments were run locally.** The repository includes official test metrics for 3,000 labelled test images, model checkpoints, training logs and prediction arrays. Do not confuse these with the earlier synthetic smoke-test artifacts under `results/smoke/`.

| Configuration | Accuracy | Macro F1 | Test inference |
|---|---:|---:|---:|
| ResNet18 baseline | **91.53%** | **91.66%** | 9.2 min |
| DQN | 86.77% | 86.87% | 77.1 min |
| REINFORCE | 87.07% | 87.18% | 20.4 min |
| Deep SARSA | 87.07% | 87.18% | 18.8 min |

All configurations were evaluated on the same 3,000-image labelled test set. The full-image baseline outperformed the RL approaches in this experiment. REINFORCE and SARSA produced identical recorded test predictions and metrics; this is a limitation/diagnostic finding, not evidence that the algorithms are generally equivalent.

## Dataset and split

- Classes: buildings, forest, glacier, mountain, sea, street.
- Training split: 11,928 images.
- Validation split: 2,106 images (stratified 15% holdout from the labelled training folder).
- Official labelled test set: 3,000 images.
- Unlabelled prediction folder: 7,301 images; not used for scored evaluation.

## Method

A pretrained ResNet18 is used as the classifier. The RL environment maintains a square observation window and offers six actions: move up/down/left/right, shrink, or select. The agents operate on an 84×84 internal representation of the crop. DQN uses replay and a target network; REINFORCE uses a stochastic policy and discounted returns; Deep SARSA uses on-policy TD learning.

During evaluation, region selection is label-free and uses maximum softmax confidence to track the best crop. Ground-truth labels are used after rollout for offline metrics. Average evaluation reward is recorded as 0.0 because the training reward is not computed from labels during evaluation.

## Reproducing

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

The full run requires the Intel dataset at `data/intel/` and is computationally expensive on CPU. Existing final metrics are available in:
- `results/baseline/baseline_test_metrics.json`
- `results/dqn/test_metrics.json`
- `results/reinforce/test_metrics.json`
- `results/sarsa/test_metrics.json`

Training histories and episode logs are in `results/logs/`. Smoke-test artifacts in `results/smoke/` are synthetic pipeline checks and must not be reported as real-data experiment results.

## Tests

The final local test run reported **26 passed**. Run `python -m pytest -q` to repeat the test suite.

## Final report

See `documentation/Project_Report.pdf` for the final experiment report and graphs. The report discusses the accuracy gap, computational overhead, early stopping behaviour, identical REINFORCE/SARSA predictions, and limitations (single seed, no final multi-seed confidence intervals).
