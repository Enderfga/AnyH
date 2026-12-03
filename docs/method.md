# How the code follows the paper

Everything below lives in [`anyh/model.py`](../anyh/model.py) and [`anyh/deploy.py`](../anyh/deploy.py).

## Inputs

At each replan the policy reads the last `n_obs_steps = 8` observations. Every camera image (84×84) goes through its own ResNet-18 (ImageNet initialization, BatchNorm replaced by GroupNorm, random 76×76 crops in training and center crops at evaluation). The image features of the 8 steps and the proprioceptive state (end-effector position and quaternion on robomimic) are concatenated and projected to the condition `c` (`AnyHPolicy.encode`). The same 8-step proprioceptive history passes through three strided 1-D convolutions to give the source latent `z` (`HistoryEncoder`).

## The horizon pathway

`h` is normalized to `h / H_max` with `H_max = 32` and embedded with sinusoidal features and a small MLP (`horizon_embedding`). The embedding enters three modules:

| Module | Paper | Code | How `h` enters |
|---|---|---|---|
| target encoder | `E_fut` | `FutureEncoder` | concatenated to the flattened, zero-padded chunk |
| flow network | `u_θ` | `FlowNet` | added to the modulation signal of every block |
| decoder | `D_θ` | `ActionDecoder` | added after the input projection |

Because the embedding is continuous, integers between the training menu points are valid inputs; `predict_action` accepts any `2 ≤ h ≤ H_max`.

## Eq. 1: single-pass flow map

```python
z_h = z + (h / H_max) * flow_net(z, c, h)     # AnyHPolicy.flow_map
chunk = decoder(z_h, h)[:, :h]                # AnyHPolicy.predict_action
```

One network evaluation per chunk. The flow network keeps A2A's flow-time pathway, evaluated at `t = 0`.

## Eq. 2 and Eq. 3: random-horizon prefix supervision

`AnyHPolicy.compute_loss`:

1. Draw `h` uniformly from `horizon_menu = [2, 4, 8, 16, 32]` for every sample.
2. Zero the demonstration chunk after position `h` and encode it with `h`: `e_h = E_fut(a_pad, h)`.
3. Predict `z_h` with the flow map.
4. Loss = `2 · MSE(z_h, e_h) + 0.5 · (L1(D(z_h, h)) + L1(D(e_h, h)))`, where both L1 terms average over the supervised entries `i ≤ h` of the minibatch only.

The latent term has weight 2 because A2A's objective contains the endpoint regression twice, as its flow loss and as its one-step consistency loss, and the two coincide for a single-pass map. There is no Jacobian-vector-product MeanFlow term and no KL term. The test `tests/test_anyh.py::test_actions_beyond_h_are_not_supervised` checks that actions after the prefix do not change the loss.

## Eq. 5 to 7: deployment interface

| Paper | Code |
|---|---|
| stall-free floor `h_min(L) = ⌈2L + m⌉`, `m = 2` | `latency_floor` |
| latency-only dial `g(L) = clip(⌈2L + m⌉, 2, H_max)` | `LatencyDial` |
| two-signal controller `g(L, v) = clip(round(αL + βv + γ), 2, H_max)`, least-squares fit | `AffineController.fit` |
| asynchronous execution: request when at most `L` actions remain, skip the `L` stale actions of the new chunk | `AsyncChunkQueue` |

`tests/test_anyh.py::test_stall_free_floor` checks that `h = 2L` never stalls and `h = 2L − 1` does.

## Training recipe

`configs/square.yaml` holds the values reported in the paper: AdamW (learning rate 1e-4, betas 0.95 and 0.999, weight decay 1e-6), 500 warm-up steps into a cosine schedule, EMA weights with power 0.75, batch size 32, 250 updates per epoch for 300 epochs, latent width 512, four layers in every module.
