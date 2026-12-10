# Technical architecture

```
Dataset (seg_train/test/pred) -> classifiers.dataset (discovery, stratified split, LRU cache)
        |                                   |
        v                                   v
classifiers.trainer -> baseline.pt     environment.ImageRegionEnv  <-- frozen Classifier (classifiers.cnn)
                                            |  obs 224x224x3, reward (environment.reward)
                                            v
                 agents: DQN | REINFORCE | Deep SARSA  (agents.networks: conv encoder + head)
                                            |
        training.common (shared loop, val eval, checkpoint/resume) -> checkpoints/, results/logs/
                                            |
        evaluation (metrics, evaluate, comparison, ablation) -> results/metrics, results/predictions
                                            |
        visualization (plots, image_visualization) -> results/graphs
```
Key modules: `environment/observation.py` (window geometry, clamping), `environment/reward.py` (reward), `environment/image_env.py` (Gymnasium API, termination, best-window tracking, label-free evaluation mode), `training/common.py` (one loop, three algorithms, comparable conditions), `evaluation/comparison.py` (four-way comparison + random control).
