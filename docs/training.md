# Training

## Data

Any robomimic task works the same way as Square: download the raw demonstrations, render the cameras you want at 84×84 with `scripts/render_robomimic.py`, and convert with `scripts/convert_robomimic.py`. The converter writes one `rgb_<camera>` array per camera, the concatenated `--state_keys` as `state`, and the actions unchanged.

| Task | Cameras | State keys | Action dim |
|---|---|---|---|
| Lift, Can, Square | `agentview robot0_eye_in_hand` | `robot0_eef_pos robot0_eef_quat` | 7 |
| ToolHang | `sideview robot0_eye_in_hand` | `robot0_eef_pos robot0_eef_quat` | 7 |
| Transport | `shouldercamera0 shouldercamera1 robot0_eye_in_hand robot1_eye_in_hand` | `robot0_eef_pos robot0_eef_quat robot1_eef_pos robot1_eef_quat` | 14 |

Copy `configs/square.yaml` and change the `task` block to match: `zarr`, `hdf5`, `cameras`, `state_keys`, `state_dim`, `action_dim` and `max_steps` (400 for Lift, Can and Square, 700 for ToolHang and Transport).

## Config fields

Every field can be overridden on the command line:

```bash
python scripts/train.py --config configs/square.yaml train.device=cuda:1 train.out_dir=outputs/square_s43 train.seed=43
```

| Field | Meaning |
|---|---|
| `model.H_max` | longest chunk the decoder emits; requests must satisfy `2 ≤ h ≤ H_max` |
| `model.horizon_menu` | horizons sampled in training; the menu should span the range you will request |
| `model.latent_weight`, `model.recon_weight` | weights of the latent and reconstruction terms (2 and 0.5) |
| `model.pretrained_vision` | ImageNet initialization of the ResNet-18 encoders |
| `train.steps_per_epoch` | updates per epoch; the cosine schedule is defined over full passes of the data |
| `train.save_every` | checkpoint interval in epochs; each checkpoint stores the model, the EMA weights and the config |

## Evaluation

`scripts/eval_robomimic.py` rebuilds the environment from the hdf5 file named in the checkpoint config, keeps the last `n_obs_steps` observations, and replans whenever the action queue asks for a new chunk. It reports the success rate over `--n_episodes` seeded episodes and, with `--out`, writes per-episode results to JSON. Evaluation uses the EMA weights.
