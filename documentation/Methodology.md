# Methodology

**Data.** Official `seg_train` is split 85/15 (stratified, seeded) into train/val; official labelled `seg_test` is the test set; `seg_pred` is unlabelled and never scored. Images are resized to 224x224 and ImageNet-normalised. An LRU cache (hybrid RAM/disk loading) avoids holding the dataset in RAM.

**Baseline.** ResNet18 (ImageNet weights if downloadable, random init otherwise) with a 6-way head; Adam, cosine LR, flip augmentation, AMP on CUDA, early stopping on validation loss, best checkpoint kept. The same frozen network scores crops inside the environment.

**Environment (Gymnasium).** State: uint8 224x224x3 crop of the current window. Window: square (x, y, side), initial side = `start_frac` x shorter image side (default 0.7, centred). Actions: up, down, left, right (step = `move_frac` x side), shrink (x `shrink_factor` around the centre, floor `min_frac`), select. Window is clamped inside the image. Documented design decision: the *state* stays 224x224x3 but agent networks bilinearly down-sample it to 84x84 inside the network for CPU feasibility; no extra numeric features are given.

**Metric m_t.** Training: p_t = softmax probability of the true class. Evaluation: max softmax probability (label-free). Improvement, best-window tracking and termination counters all use m_t.

**Reward.** r_t = (p_t - p_{t-1}) + 0.5 (c_t - c_{t-1}) - 0.01 - 0.005*1[shrink] + 1[select] * 0.5 (2 c_t - 1), c_t = 1[argmax = y]. Labels enter only here (training signal) and in offline metrics; they are never part of the observation.

**Termination.** (A) max steps, (B) max consecutive steps without improvement over the previous step, (C) max steps since the best metric of the episode, plus the select action. The best window (by m_t) is kept; at evaluation the prediction is the classifier's output on that window.

**Agents.** DQN: Q-network, epsilon-greedy (linear decay), replay buffer, target network, Huber loss on y = r + gamma max_a' Q_target(s', a'). Deep SARSA: same Q-network, no replay/target, online update y = r + gamma Q(s', a') with a' the action actually taken (on-policy). REINFORCE: softmax policy network, batches of episodes, discounted returns, return normalisation, entropy bonus. Tabular SARSA is not used because the state is a raw image.

**Evaluation.** Identical split, classifier and best-window rule for all configurations. Metrics: accuracy, macro precision/recall/F1, confusion matrix, average steps, classifier calls per image, training time, inference time, average episode reward. A random-policy control and the "initial window, no moves" accuracy are reported to separate learned localisation from plain centre-cropping and from best-of-N window search. Sweeps over gamma, learning rate, epsilon schedule, episodes, max steps, window size, movement step, reward weights are supported by `evaluation/ablation.py`.
