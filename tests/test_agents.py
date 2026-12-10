import numpy as np, torch
from agents.dqn import DQNAgent
from agents.reinforce import ReinforceAgent, discounted_returns
from agents.sarsa import SarsaAgent

def obs(): return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
def wsum(m): return sum(p.detach().abs().sum().item() for p in m.parameters())

def test_discounted_returns(): assert np.allclose(discounted_returns([1, 1, 1], 0.5), [1.75, 1.5, 1.0])

def test_dqn_update_changes_weights_and_target_sync(cfg):
    cfg["agent"].update(batch_size=4, target_update=2); ag = DQNAgent(cfg, torch.device("cpu"))
    assert ag.update() is None
    for _ in range(8): ag.observe(obs(), np.random.randint(6), np.random.randn(), obs(), 0.0)
    w0 = wsum(ag.q); l1 = ag.update(); assert l1 is not None and wsum(ag.q) != w0
    t0 = wsum(ag.target); ag.update(); assert wsum(ag.target) != t0       # synced after target_update updates

def test_dqn_epsilon_greedy(cfg):
    ag = DQNAgent(cfg, torch.device("cpu")); ag.epsilon = 1.0; assert len({ag.act(obs(), True) for _ in range(40)}) > 1
    ag.epsilon = 0.0; o = obs(); assert len({ag.act(o, True) for _ in range(5)}) == 1

def test_sarsa_update_uses_next_action(cfg):
    ag = SarsaAgent(cfg, torch.device("cpu")); s, s2 = obs(), obs(); w0 = wsum(ag.q)
    l = ag.update(s, 1, 0.5, s2, 3, False); assert np.isfinite(l) and wsum(ag.q) != w0
    assert ag.update(s, 1, 0.5, s2, 3, True) is not None

def test_sarsa_target_value(cfg):
    ag = SarsaAgent(cfg, torch.device("cpu")); s, s2 = obs(), obs()
    with torch.no_grad(): q_next = ag.q(torch.from_numpy(s2)[None])[0, 2].item(); q_sa = ag.q(torch.from_numpy(s)[None])[0, 0].item()
    y = 1.0 + ag.gamma * q_next; expected = torch.nn.functional.smooth_l1_loss(torch.tensor(q_sa), torch.tensor(y)).item()
    assert abs(ag.update(s, 0, 1.0, s2, 2, False) - expected) < 1e-4

def test_reinforce_update(cfg):
    ag = ReinforceAgent(cfg, torch.device("cpu")); w0 = wsum(ag.pi)
    ag.store_episode([obs() for _ in range(3)], [0, 1, 2], [0.1, -0.2, 0.5]); ag.store_episode([obs() for _ in range(2)], [3, 4], [0.3, 0.1])
    assert np.isfinite(ag.update()) and wsum(ag.pi) != w0 and ag.update() is None

def test_checkpoint_roundtrip(cfg, tmp_path):
    for cls in (DQNAgent, SarsaAgent, ReinforceAgent):
        a = cls(cfg, torch.device("cpu")); p = str(tmp_path / f"{cls.name}.pt"); a.save(p, {"episode": 7})
        b = cls(cfg, torch.device("cpu")); assert b.load(p)["episode"] == 7
        o = obs(); a.epsilon = b.epsilon = 0.0
        assert a.act(o, False) == b.act(o, False)
