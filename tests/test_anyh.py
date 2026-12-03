"""Fast CPU checks: horizon addressing, prefix-only supervision, and the deployment queue."""

import numpy as np
import torch

from anyh.deploy import AffineController, AsyncChunkQueue, LatencyDial, latency_floor
from anyh.model import AnyHPolicy
from anyh.normalizer import FieldNormalizer, Normalizer

CAMS, T, H, A, S = ["agentview"], 8, 32, 7, 7


def make_policy():
    torch.manual_seed(0)
    p = AnyHPolicy(cameras=CAMS, state_dim=S, action_dim=A, n_obs_steps=T, H_max=H,
                   pretrained_vision=False, latent_dim=64, ae_hidden_dim=64, flow_hidden_dim=64)
    norm = Normalizer()
    norm["action"] = FieldNormalizer.fit(np.random.randn(100, A).astype(np.float32))
    norm["state"] = FieldNormalizer.fit(np.random.randn(100, S).astype(np.float32))
    norm["agentview"] = FieldNormalizer.image()
    p.normalizer = norm
    return p.eval()


def obs(B=2):
    return {"agentview": torch.rand(B, T, 3, 84, 84), "state": torch.randn(B, T, S)}


def test_any_integer_horizon():
    p = make_policy()
    o = obs()
    for h in range(2, H + 1):
        assert p.predict_action(o, h).shape == (2, h, A)


def test_chunk_depends_on_h():
    p = make_policy()
    o = obs()
    a8, a11 = p.predict_action(o, 8), p.predict_action(o, 11)
    assert not torch.allclose(a8, a11[:, :8])


def test_actions_beyond_h_are_not_supervised():
    p = make_policy()
    p.horizon_menu = [4]
    seq = T + H - 1
    batch = {"obs": {"agentview": torch.rand(2, seq, 3, 84, 84), "state": torch.randn(2, seq, S)},
             "action": torch.randn(2, seq, A)}
    torch.manual_seed(1)
    l1 = p.compute_loss(batch)["loss"]
    batch["action"][:, T - 1 + 4 :] += 10.0  # change everything after the 4-step prefix
    torch.manual_seed(1)
    l2 = p.compute_loss(batch)["loss"]
    assert torch.allclose(l1, l2)


def test_latency_dial():
    assert latency_floor(0) == 2 and latency_floor(4) == 10
    assert LatencyDial(H_max=32)(20) == 32
    c = AffineController.fit(L=[0, 4, 8], v=[0.1, 0.1, 0.1], h_best=[2, 10, 18])
    assert c(4, 0.1) == 10


def run_queue(h, L, steps=200):
    q = AsyncChunkQueue(L, hold_fn=lambda last: np.zeros_like(last))
    for _ in range(steps):
        if q.needs_request():
            q.submit(np.ones((h, A)))
        q.pop()
    return q.stalls


def test_stall_free_floor():
    for L in [1, 2, 4, 8]:
        assert run_queue(2 * L, L) == 0          # h - L >= L covers the next wait
        if 2 * L - 1 > L:
            assert run_queue(2 * L - 1, L) > 0   # one step short of the floor stalls
        assert run_queue(latency_floor(L), L) == 0
