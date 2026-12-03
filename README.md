<p align="center"><img src="assets/teaser.gif" width="100%"/></p>

<h1 align="center">AnyH: One Action-Chunking Policy for Any Execution Horizon</h1>

<p align="center">
  🌐 <a href="https://enderfga.cn/AnyH">Project Page</a> •
  📄 <a href="https://arxiv.org/abs/2612.04360">Paper</a> •
  📘 <a href="docs/method.md">Code walkthrough</a>
</p>

**AnyH** turns the execution horizon of an action-chunking policy into a runtime input. One set of weights generates a chunk for any integer horizon h in [2, 32] in a single network pass, including horizons it never saw in training, so a controller can lengthen the horizon to cover inference delay and shorten it when the scene moves fast. This repository contains the A2A-based implementation used for the robomimic experiments.

## News

- **[2026-12]** Training, evaluation at any horizon, and the deployment controllers released.

## Highlights

- 🎛️ **One model, any horizon**: h enters the target encoder, the flow network and the decoder, so every integer in [2, 32] is a valid request, including the 26 that are never sampled in training.
- ⚡ **One network pass per chunk**: a horizon-scaled flow map replaces iterative sampling and runs 11 to 12 times faster than ten-step flow sampling.
- 🎯 **No per-horizon retraining**: on robomimic Square, one model matches or exceeds five separately trained specialists at every horizon they were trained for.
- ⏱️ **Latency dial**: the label-free rule h = ⌈2L + 2⌉ keeps execution stall-free under an inference delay of L control steps, and completes 59 of 60 trials on a Franka arm across three injected delays.

## Method

<p align="center"><img src="assets/method.png" width="100%"/></p>

Each training sample draws h from the menu {2, 4, 8, 16, 32}, encodes the zero-padded h-step prefix of the demonstration as the target latent, and supervises only the first h actions. At inference the flow map z_h = z + (h / 32) u(z, o, h) produces the chunk in one pass, and an external controller chooses h from measured latency and scene speed. [docs/method.md](docs/method.md) maps every equation of the paper to the code.

## Quick Start

Install (Python 3.10, one GPU for training; evaluation also runs on CPU):

```bash
git clone https://github.com/Enderfga/AnyH && cd AnyH
pip install -r requirements.txt
pip install --no-deps robomimic==0.3.0
```

Download the Square demonstrations, render them at 84×84 from the front and wrist cameras, and convert them to zarr:

```bash
python -m robomimic.scripts.download_datasets --tasks square --dataset_types ph --hdf5_types raw --download_dir data/robomimic
python scripts/render_robomimic.py --done_mode 2 --dataset data/robomimic/square/ph/demo_v141.hdf5 --output_name image_84.hdf5 \
    --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84
python scripts/convert_robomimic.py --hdf5 data/robomimic/square/ph/image_84.hdf5 --out data/square_ph_84.zarr
```

Train one model for all horizons, then roll it out at a trained horizon, at an untrained one, and under an emulated inference delay of four steps with the latency dial choosing h:

```bash
python scripts/train.py --config configs/square.yaml
python scripts/eval_robomimic.py --ckpt outputs/square/epoch_0300.pt --h 8
python scripts/eval_robomimic.py --ckpt outputs/square/epoch_0300.pt --h 11
python scripts/eval_robomimic.py --ckpt outputs/square/epoch_0300.pt --latency 4 --controller dial
```

- 📘 **How the code follows the paper**: equations, modules and losses ([walkthrough](docs/method.md)).
- 🏋️ **Training on other robomimic tasks**: cameras, state keys and config fields ([guide](docs/training.md)).
- 🤖 **Using AnyH in your own control loop**: the policy call, the controllers and the asynchronous action queue ([guide](docs/deployment.md)).

## Citation

```bibtex
@misc{fang2026anyh,
  title  = {AnyH: One Action-Chunking Policy for Any Execution Horizon},
  author = {Fang, Guian and Ci, Hai and Shou, Mike Zheng},
  year   = {2026},
  eprint = {2612.04360},
  archivePrefix = {arXiv}
}
```

## Acknowledgement

AnyH builds on [A2A](https://github.com/JIAjindou/A2A_Flow_Matching), whose history-to-future latent flow and network design it keeps. The data pipeline and the image encoder follow [Diffusion Policy](https://github.com/real-stanford/diffusion_policy), and the simulated tasks come from [robomimic](https://github.com/ARISE-Initiative/robomimic) and [robosuite](https://github.com/ARISE-Initiative/robosuite).

## License

The code is released under the [Apache License 2.0](LICENSE).
