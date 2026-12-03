import torch
from omegaconf import OmegaConf

from anyh.model import AnyHPolicy, build_policy


def load_policy(path: str, device="cpu", use_ema: bool = True):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ckpt["config"])
    cfg.model.pretrained_vision = False  # weights come from the checkpoint
    policy = build_policy(cfg)
    state = ckpt["ema" if use_ema else "model"]
    policy.normalizer.load_fields({k[len("normalizer."):]: v for k, v in state.items() if k.startswith("normalizer.")})
    policy.load_state_dict(state)
    return policy.to(device).eval(), cfg
