"""Train an AnyH policy from a demonstration zarr.

    python scripts/train.py --config configs/square.yaml [key=value ...]

Checkpoints (model, EMA weights, normalizer, resolved config) go to train.out_dir.
"""

import argparse
import math
import os
import random
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anyh.data import SequenceDataset, to_torch  # noqa: E402
from anyh.model import EMA, build_policy  # noqa: E402


def cosine_with_warmup(optimizer, warmup: int, total: int):
    def factor(step):
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/square.yaml")
    args, overrides = ap.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides))
    tc = cfg.train

    random.seed(tc.seed)
    np.random.seed(tc.seed)
    torch.manual_seed(tc.seed)
    device = torch.device(tc.device if torch.cuda.is_available() or not str(tc.device).startswith("cuda") else "cpu")

    dataset = SequenceDataset(
        cfg.task.zarr, cfg.task.cameras, cfg.model.n_obs_steps, cfg.model.H_max,
        pad_after=tc.pad_after, val_ratio=tc.val_ratio, seed=tc.seed,
    )
    policy = build_policy(cfg)
    policy.normalizer = dataset.get_normalizer()
    policy.to(device)
    ema = EMA(policy, power=tc.ema_power)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=tc.lr, betas=tuple(tc.betas), weight_decay=tc.weight_decay)
    # As in the A2A / Diffusion Policy trainer, the cosine horizon counts full passes over the
    # data, while each epoch runs at most steps_per_epoch updates.
    full_pass = len(dataset) // tc.batch_size
    scheduler = cosine_with_warmup(optimizer, tc.warmup_steps, full_pass * tc.epochs)

    os.makedirs(tc.out_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(tc.out_dir, "config.yaml"))
    print(f"{len(dataset)} training windows, {sum(p.numel() for p in policy.parameters()) / 1e6:.1f}M parameters, device {device}")

    rng = np.random.default_rng(0)
    for epoch in range(1, tc.epochs + 1):
        policy.train()
        logs, t0 = [], time.time()
        for batch in dataset.batches(tc.batch_size, tc.steps_per_epoch, rng):
            out = policy.compute_loss(to_torch(batch, policy.cameras, device))
            optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            optimizer.step()
            scheduler.step()
            ema.step(policy)
            logs.append({k: v.item() for k, v in out.items()})
        mean = {k: np.mean([l[k] for l in logs]) for k in logs[0]}
        print(f"epoch {epoch:4d}  " + "  ".join(f"{k} {v:.4f}" for k, v in mean.items())
              + f"  lr {scheduler.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)

        if epoch % tc.save_every == 0 or epoch == tc.epochs:
            path = os.path.join(tc.out_dir, f"epoch_{epoch:04d}.pt")
            torch.save({"config": OmegaConf.to_container(cfg, resolve=True), "epoch": epoch,
                        "model": policy.state_dict(), "ema": ema.model.state_dict()}, path)
            print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
