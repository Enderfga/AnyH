"""Per-key affine normalization (the "limits" mode of Diffusion Policy).

Low-dimensional keys are mapped to [-1, 1] per dimension from their dataset min/max; images
stored in [0, 1] are mapped to [-1, 1]. Dimensions with a range below 1e-4 are centered only.
"""

from typing import Dict

import numpy as np
import torch
import torch.nn as nn


class FieldNormalizer(nn.Module):
    def __init__(self, scale: torch.Tensor, offset: torch.Tensor):
        super().__init__()
        self.register_buffer("scale", scale.float())
        self.register_buffer("offset", offset.float())

    @classmethod
    def fit(cls, data: np.ndarray, range_eps: float = 1e-4) -> "FieldNormalizer":
        x = torch.from_numpy(np.asarray(data, dtype=np.float32)).reshape(-1, data.shape[-1])
        lo, hi = x.min(dim=0).values, x.max(dim=0).values
        rng = hi - lo
        flat = rng < range_eps
        rng[flat] = 2.0
        scale = 2.0 / rng
        offset = -1.0 - scale * lo
        offset[flat] = -lo[flat]
        return cls(scale, offset)

    @classmethod
    def image(cls) -> "FieldNormalizer":
        return cls(torch.tensor([2.0]), torch.tensor([-1.0]))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.offset

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.offset) / self.scale


class Normalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.fields = nn.ModuleDict()

    def __getitem__(self, key: str) -> FieldNormalizer:
        return self.fields[key]

    def __setitem__(self, key: str, value: FieldNormalizer):
        self.fields[key] = value

    def normalize(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: self.fields[k].normalize(v) for k, v in data.items()}

    def load_fields(self, state_dict: Dict[str, torch.Tensor]):
        """Rebuild the fields from a saved state dict (keys like 'fields.<name>.scale')."""
        names = sorted({k.split(".")[1] for k in state_dict if k.startswith("fields.")})
        for n in names:
            self.fields[n] = FieldNormalizer(state_dict[f"fields.{n}.scale"], state_dict[f"fields.{n}.offset"])
