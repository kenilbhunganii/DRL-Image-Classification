import numpy as np
from classifiers.dataset import build_splits
from environment.image_env import ImageRegionEnv
from environment.observation import *
from environment.reward import RewardConfig, compute_reward

def mk(synth, dummy_clf, cfg, **kw):
    sp = build_splits(synth, 0.25, 1); c = dict(cfg["env"]); c.update(kw)
    return ImageRegionEnv(sp.train, dummy_clf, c, training=True, seed=0)

def test_obs_shape(synth, dummy_clf, cfg):
    env = mk(synth, dummy_clf, cfg); o, _ = env.reset(); assert o.shape == (224, 224, 3) and o.dtype == np.uint8

def test_all_six_actions_stay_inside(synth, dummy_clf, cfg):
    env = mk(synth, dummy_clf, cfg, max_steps=100, max_no_improve=100, max_since_best=100); env.reset(); H, W = env.img.shape[:2]
    for a in [UP, UP, UP, UP, UP, LEFT, LEFT, LEFT, LEFT, LEFT, DOWN] * 3 + [RIGHT] * 15 + [SHRINK] * 10:
        env.step(a); w = env.win; assert 0 <= w.x and 0 <= w.y and w.x + w.side <= W and w.y + w.side <= H and w.side >= env.min_side

def test_actions_change_window(synth, dummy_clf, cfg):
    env = mk(synth, dummy_clf, cfg, max_steps=100, max_no_improve=100, max_since_best=100); env.reset(); env.win = Window(20, 20, 60)
    for a, f in [(UP, lambda w: w.y < 20), (DOWN, lambda w: w.y > 20), (LEFT, lambda w: w.x < 20), (RIGHT, lambda w: w.x > 20), (SHRINK, lambda w: w.side < 60)]:
        env.win = Window(20, 20, 60); env.step(a); assert f(env.win), a

def test_select_terminates(synth, dummy_clf, cfg):
    env = mk(synth, dummy_clf, cfg); env.reset(); _, _, term, trunc, info = env.step(SELECT); assert term and info["termination"] == "select"

def test_max_steps_termination(synth, dummy_clf, cfg):
    env = mk(synth, dummy_clf, cfg, max_steps=3, max_no_improve=99, max_since_best=99); env.reset()
    for _ in range(3): _, _, t, u, info = env.step(LEFT)
    assert u and info["termination"] == "max_steps"

def test_no_improve_termination(synth, dummy_clf, cfg):
    env = mk(synth, dummy_clf, cfg, max_steps=50, max_no_improve=2, max_since_best=99); env.reset(); env.win = Window(0, 0, 60)
    for _ in range(2): _, _, t, u, info = env.step(UP)       # window cannot move -> identical score -> no improvement
    assert u and info["termination"] == "no_improve"

def test_since_best_termination(synth, dummy_clf, cfg):
    env = mk(synth, dummy_clf, cfg, max_steps=50, max_no_improve=99, max_since_best=2); env.reset(); env.win = Window(0, 0, 60)
    for _ in range(2): _, _, t, u, info = env.step(UP)
    assert u and info["termination"] == "since_best"

def test_best_window_tracked(synth, dummy_clf, cfg):
    env = mk(synth, dummy_clf, cfg, max_steps=10, max_no_improve=99, max_since_best=99); env.reset()
    for a in [LEFT, SHRINK, RIGHT, DOWN]: env.step(a)
    assert env.best_metric >= env.metric - 1e-9

def test_eval_mode_is_label_free(synth, dummy_clf, cfg):
    sp = build_splits(synth, 0.25, 1); env = ImageRegionEnv(sp.train, dummy_clf, dict(cfg["env"]), training=False, seed=0); env.reset()
    probs = dummy_clf.predict_proba(np.zeros((1, 224, 224, 3), np.uint8)); _, reward, _, _, info = env.step(LEFT)
    assert abs(env.metric - max(dummy_clf.predict_proba(env._obs()[None])[0])) < 1e-6   # metric = max confidence, not true-class prob
    assert reward == 0.0 and info["label"] is None  # no ground-truth reward or label exposure in evaluation

def test_reward_terms():
    c = RewardConfig(0.01, 0.005, 0.5, 0.5)
    assert abs(compute_reward(0.2, 0.6, False, True, False, False, c) - (0.4 + 0.5 - 0.01)) < 1e-9
    assert compute_reward(0.5, 0.5, True, True, True, False, c) == -(0.015)
    assert compute_reward(0.5, 0.5, True, True, False, True, c) > 0 > compute_reward(0.5, 0.5, False, False, False, True, c)
