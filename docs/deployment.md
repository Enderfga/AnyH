# Using AnyH in your own control loop

## The policy call

```python
import torch
from anyh.checkpoint import load_policy

policy, cfg = load_policy("outputs/square/epoch_0300.pt", device="cuda")

# obs: the last n_obs_steps observations, batch first
#   obs[camera]  (B, 8, 3, 84, 84) float in [0, 1]
#   obs["state"] (B, 8, state_dim)
chunk = policy.predict_action(obs, h=11)   # (B, 11, action_dim), one network pass
```

`h` may change at every call. Requests for different horizons from the same observation share the encoders; only the horizon embedding differs.

## Choosing h

```python
from anyh.deploy import LatencyDial, AffineController

dial = LatencyDial(H_max=32)             # h = clip(ceil(2L + 2), 2, 32), no labels needed
h = dial(L=4)                            # 10

# with a scene-speed signal v and calibration rollouts:
# fit to the best horizon found for each (L, v) condition
ctrl = AffineController.fit(L=[0, 4, 8], v=[0.05, 0.05, 0.05], h_best=[2, 10, 18])
h = ctrl(L=4, v=0.05)
```

## Executing under inference delay

`AsyncChunkQueue` reproduces real-time chunking: it asks for a new chunk when at most `L` actions remain, the chunk becomes active `L` steps later with its first `L` actions dropped, and the robot holds whenever the queue is empty.

```python
from anyh.deploy import AsyncChunkQueue

queue = AsyncChunkQueue(latency=L, hold_fn=lambda last: hold_action(last))
while running:
    if queue.needs_request():
        queue.submit(policy.predict_action(observation_window(), h=dial(L))[0].cpu().numpy())
    robot.apply(queue.pop())
```

On a real robot, run inference in a separate thread and submit the chunk when it returns; the queue logic stays the same. `queue.stalls` counts the steps spent holding, which stays at zero for any `h ≥ 2L`.
