# MIRROR: Reflecting Hidden Symmetries from Offline Robot Interaction Data

Shiqi Liu<sup>1</sup>, Yihang Yao<sup>1</sup>, Peide Huang<sup>1</sup>, Mengdi Xu<sup>2</sup>, Ding Zhao<sup>1</sup>

<sup>1</sup>Carnegie Mellon University, <sup>2</sup>Stanford University

**Conference on Robot Learning (CoRL) 2026**

[Paper (arXiv:2610.17422)](https://arxiv.org/abs/2610.17422) · [Project page](https://pomdp-mirror.github.io)

<p align="center">
  <img src="assets/teaser.gif" width="600" alt="MIRROR maps an observation of a drawer task and its action (Δx, Δy, Δz, Δψ) to a transformed observation, in which the drawer is rotated, and the matching transformed action.">
</p>

This repository contains the code for the simulation experiments of the paper.

## Overview

MIRROR learns a symmetry hidden in offline robot interaction data and uses it for imitation learning. After training an image autoencoder, it learns how the rotation group SO(2) acts jointly on latent observations and actions, using an adversarial loss that matches transformed transition tuples to the data, group-consistency regularizers (identity, compatibility and invertibility) and a nontriviality term. The learned symmetry is then used for behavior cloning with frame averaging over a cyclic subgroup C<sub>n</sub> of SO(2), called EBC, whose base policy is a pretrained ResNet-18 followed by a two-layer MLP. The paper evaluates MIRROR on four simulated manipulation tasks with a Kinova Gen3 arm in robosuite, with demonstrations from scripted controllers.

## What this release contains

Included:

- The method (`mirror/`): data collection, the image autoencoder (stage 1), symmetry discovery (stage 2), the symmetry-quality metrics, and training and evaluation of the policies. It imports no simulator: it reaches an environment only through an `EnvSpec`, so you can run it on your own environment (see [Using MIRROR with your own environment](#using-mirror-with-your-own-environment)).
- The four simulated tasks and the scripted controllers that generate their demonstrations (`envs/robosuite/`).
- The baselines and ablations of the simulation experiments: the adapted SymGAN and LaLiGAN symmetry-discovery baselines, EBC-ExSym, plain BC, and the four loss ablations of MIRROR.
- Shell scripts that run the pipeline of each method for one task and seed (`scripts/`).
- `mirror.run_behavior_policy`, a viewer for the scripted controllers. It needs a display.

Not included:

- The real-robot deployment on the Kinova Gen3 (Section 6, Appendix F and Table 12 of the paper). The release contains no hardware code.
- The height-map and segmentation-mask experiments (Table 11).
- Datasets, checkpoints and results. Nothing trained is released.

### Tasks

| Task ID | Name in the paper | Action |
|---|---|---|
| `robosuite_drawer_open` | Drawer Opening | `[dx, dy, dz, yaw]` |
| `robosuite_drawer_close` | Drawer Closing | `[dx, dy, dz, yaw]` |
| `robosuite_cube_drop` | Cube Dropping | `[dx, dy, dz, gripper]` |
| `robosuite_hammer_lift` | Hammer Lifting | `[dx, dy, dz, yaw, gripper]` |

In every task, a Kinova Gen3 arm (robosuite's `Kinova3`) is driven by an operational-space controller at 20 Hz. Each policy action is held for 8 control steps, and the policy observes a 128×128 RGB image from a fixed camera. Every episode starts from a layout rotated by a random yaw angle. Each task's dataset has 100,000 training and 10,000 evaluation transitions. The two drawer tasks contain code under a non-commercial license; see [License](#license).

In the commands and paths below, `<task>` stands for a task ID from this table and `<seed>` for a training seed.

## System requirements

- **Operating system:** Linux on x86_64 with glibc 2.28 or newer. The release was tested on Ubuntu 24.04.
- **GPU:** an NVIDIA GPU whose driver supports EGL, used by PyTorch and for offscreen rendering. One job uses at most about 4.4 GB of GPU memory.
- **NVIDIA driver:** `requirements.txt` installs PyTorch 2.11.0 from PyPI, which is the CUDA 13.0 build. It needs driver 580 or newer and a GPU of compute capability 7.5 or higher.
- **Python:** 3.10, which `environment.yml` installs.
- **Compiler:** pip builds `evdev`, which robosuite pulls in through `pynput`, from source. This needs a C compiler and the Linux headers (on Ubuntu: `sudo apt install build-essential`).
- **Shell:** bash 4.4 or newer, for the shell scripts.
- **Disk:** about 6 GB for the Python environment (about 3.2 GB of downloads), and about 5 GB per task and seed for a full run.
- **Internet on first use of the ResNet-18 weights:** torchvision downloads `resnet18-f37072fd.pth` (47 MB) to `$TORCH_HOME/hub/checkpoints/` (by default `~/.cache/torch/hub/checkpoints/`). On a machine without internet access, copy the file there.
- **Optional:** `zip`, for `scripts/zip_results.sh`, and a display, for `mirror.run_behavior_policy`.

Run the Python entry points from the repository root, as `python -m mirror.<name>`: the config paths and the output folders are relative to it. The shell scripts change to the root themselves.

### Rendering

robosuite renders the camera images offscreen with EGL. Set this in every shell that runs the code:

```bash
export MUJOCO_GL=egl
```

robosuite 1.5.1 also selects EGL by itself unless `MUJOCO_GL` is `osmesa` or `glx`.

- **Rendering GPU.** `MUJOCO_EGL_DEVICE_ID` selects the EGL device that renders. Without it, robosuite uses the first id in `CUDA_VISIBLE_DEVICES`, or device 0 when that variable is unset. If you set both, `MUJOCO_EGL_DEVICE_ID` must be one of the ids in `CUDA_VISIBLE_DEVICES`.
- **PyTorch on the CPU.** To keep PyTorch off the GPU while rendering with EGL, set `CUDA_VISIBLE_DEVICES` to the empty string (for example `CUDA_VISIBLE_DEVICES= bash scripts/train_bc.sh ...`). The code then renders on device 0, or on `MUJOCO_EGL_DEVICE_ID` if you set it. Do not use `CUDA_VISIBLE_DEVICES=-1`, which robosuite rejects. The CPU is fast enough for the [quick start](#quick-start) but far too slow for full runs.
- **Without EGL.** Software rendering with OSMesa might work (`MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa`, with `libosmesa6` installed), but it is slow and was not tested.

## Installation

Run these commands in the repository root:

```bash
conda env create -f environment.yml
conda activate mirror
```

`environment.yml` creates a Python 3.10 environment named `mirror` from conda-forge and installs `requirements.txt` with pip. Miniconda and Anaconda check Anaconda's Terms of Service when their `defaults` channel is configured. If `conda env create` stops with `CondaToSNonInteractiveError`, create the environment from conda-forge only:

```bash
conda create -n mirror --override-channels -c conda-forge python=3.10 pip
conda activate mirror
pip install -r requirements.txt
```

## Quick start

This smoke test runs the MIRROR pipeline on Cube Dropping, with tiny datasets and one training step per model. It takes about 5 minutes on one RTX 5090.

```bash
export MUJOCO_GL=egl
export WANDB_MODE=disabled   # no W&B logging for the smoke test
bash scripts/train_mirror.sh robosuite_cube_drop 0 --debug
```

`train_mirror.sh` first runs the shared pretraining (`train_pretrain.sh`) for seed 0, then symmetry discovery, the figures of the symmetry, the EBC-MIRROR policies and the symmetry scores, all with `--debug` settings. Numbers from `--debug` runs are meaningless.

Debug runs write to the same `data/` and `evaluation_results/` folders as full runs, and a debug pretraining overwrites the datasets of its seed. Use a seed that you will not use for full runs, and clean up afterwards. On a fresh checkout, this deletes everything the smoke test wrote:

```bash
rm -rf data evaluation_results
```

If you ran it with W&B logging on, also delete `wandb/`.

## Names in the paper and in the code

| Paper name | Config | Script | `mirror.train_policy --model` | Result folder |
|---|---|---|---|---|
| MIRROR, EBC-MIRROR | `configs/symmetry/<task>_mirror.yaml` | `train_mirror.sh` | `discovered` | `discovered_c<n>` |
| SymGAN, EBC-SymGAN | `configs/symmetry/<task>_symgan.yaml` | `train_symgan.sh` | `discovered` | `discovered_c<n>` |
| LaLiGAN, EBC-LaLiGAN | `configs/symmetry/<task>_laligan.yaml` | `train_laligan.sh` | `discovered` | `discovered_c<n>` |
| w/o L_adv, w/o L_id, w/o L_comp, w/o L_inv | `configs/symmetry/<task>_mirror_wo_adv.yaml`, `_wo_id`, `_wo_comp`, `_wo_inv` | `train_ablations.sh` | no policies | |
| EBC-ExSym | `configs/data_collection/<task>_all.yaml` | `train_exsym.sh` | `exsym` | `exsym_c<n>` |
| BC | `configs/data_collection/<task>_all.yaml` | `train_bc.sh` | `bc` | `bc` |

- A config's file name without `.yaml` is the experiment name: the Python entry points take it as `--exp`, and the output folders are named after it (for example `--exp robosuite_cube_drop_mirror`).
- The loss weights `w_adv`, `w_id`, `w_comp` and `w_inv` in each symmetry config weight L_adv, L_id, L_comp and L_inv. MIRROR sets all four to 1, SymGAN keeps only `w_adv`, LaLiGAN keeps `w_adv` and `w_id`, and each ablation sets one of them to 0.
- SymGAN and LaLiGAN are the paper's adapted baselines: they use MIRROR's model and the same SO(2) group, trained with a subset of the loss terms. They are not the original implementations and contain no code from them.
- EBC-ExSym uses a hand-designed symmetry instead of a learned one: rotation of the image and of the planar part of the action. It trains no symmetry model, so like BC it uses the data-collection config.
- Every method uses the same pretraining of `<task>_all`: its datasets and its image autoencoder.
- `--group_order n` selects the subgroup C<sub>n</sub> for frame averaging; the scripts use n = 16, 8, 4 and 2. BC has no group order.
- Result folders are in `evaluation_results/policy_models/<exp>/`.

## Running the pipeline

### Pipeline

For each task and seed, the scripts run these stages:

1. **Pretraining**, shared by every method (`train_pretrain.sh`): collect 100,000 training and 10,000 evaluation transitions with the scripted controller (`mirror.collect_data`), train the image autoencoder for 100,000 steps (`mirror.train_obs_feature`), and add its features to the datasets (`mirror.add_obs_feature`).
2. **Symmetry discovery** (`mirror.train_symmetry`): 100,000 steps for each symmetry model.
3. **Symmetry evaluation** (`mirror.eval_symmetry`) at the 100,000-step checkpoint: figures with C4, then the symmetry scores (`--invariance` and `--invertibility` with C256, `--compatibility` with C16).
4. **Policies** (`mirror.train_policy`): 300,000 training steps, then `--eval`, which runs 500 episodes with the final checkpoint and writes the success rate.

The seed selects the datasets (the `seed_<seed>` folders) and seeds every model trained on them.

### Scripts

The scripts are in `scripts/`. Each `train_*.sh` script takes `<task> <seed> [--debug]`, works from any directory, and prints its usage with `--help`.

| Script | What it runs |
|---|---|
| `train_pretrain.sh` | step 1 |
| `train_mirror.sh` | MIRROR: discovery, figures, EBC-MIRROR at C16, C8, C4 and C2 (training and evaluation), symmetry scores |
| `train_symgan.sh` | the same for the SymGAN baseline and EBC-SymGAN |
| `train_laligan.sh` | the same for the LaLiGAN baseline and EBC-LaLiGAN |
| `train_ablations.sh` | discovery and symmetry scores for w/o L_adv, w/o L_id, w/o L_comp and w/o L_inv; no policies |
| `train_exsym.sh` | EBC-ExSym at C16, C8, C4 and C2 (training and evaluation) |
| `train_bc.sh` | BC (training and evaluation) |
| `eval_frame_average.sh` | evaluation only, for example of another checkpoint: `--exp NAME --seed INT --model {discovered,exsym,bc} [--checkpoint_step INT] [--num_envs INT] [--debug]` |
| `zip_results.sh` | optional: archives `evaluation_results/` and `data/` into zip files (needs `zip`) |

Pretraining runs once per task and seed. `train_pretrain.sh` writes the completion marker `data/datasets/<task>_all/seed_<seed>/pretrain_full.done` (`pretrain_debug.done` with `--debug`) only after all three of its steps succeed, so an interrupted pretraining never counts as complete. Each method script runs `train_pretrain.sh` first when the marker it needs is missing: a full run needs `pretrain_full.done`, and a debug run accepts either marker. Running `train_pretrain.sh` again redoes all three steps. Run `train_pretrain.sh` for a task and seed before you start several method scripts of that task and seed in parallel; otherwise each of them starts its own pretraining into the same folders.

A job uses at most about 4.4 GB of GPU memory, so several jobs fit on one GPU. Data collection and evaluation are mostly CPU-bound, with one simulation process per worker.

### Outputs

Results, where `<exp>` is an experiment name from the [naming table](#names-in-the-paper-and-in-the-code):

- Success rates in `evaluation_results/policy_models/<exp>/<policy>/seed_<seed>/300000/success_rate.npz`, written by `mirror.train_policy --eval`. `<policy>` is `discovered_c<n>`, `exsym_c<n>` or `bc`.
- Symmetry scores in `c256/invariance/invariance.npz`, `c256/invertibility/invertibility.npz` and `c16/compatibility/compatibility.npz` in `evaluation_results/symmetry_models/<exp>/seed_<seed>/100000/discovered/`, written by `mirror.eval_symmetry`.

The symmetry scores are computed for each run on its 10,000 evaluation transitions D, from ResNet-18 features of the observations together with the actions and rewards (lower is better):

- **Symmetry invariance:** sliced Wasserstein distance between D and its transform gD, averaged over the 256 elements g of C256.
- **Identity:** mean squared error between D and eD, where e is the identity element.
- **Compatibility:** mean squared error between h(gD) and (hg)D, averaged over all pairs of elements of C16.
- **Invertibility:** mean squared error between D and g<sup>-1</sup>(gD), averaged over C256.

Other outputs:

- Figures of each symmetry model, in `evaluation_results/images/symmetry_models/<exp>/seed_<seed>/100000/discovered/`: observations, next observations and actions transformed by each element of C4 (`c4/visualization/obs_action/`), 2-D PCA projections of D and gD (`c4/invariance/pca/` and `c256/invariance/pca/`), and compatibility heatmaps (`c16/compatibility/compatibility_heatmap.png` and `c16/compatibility/compatibility_heatmap_dense.png`).
- Rollout videos, 20 per evaluated policy, from the policy's camera and from a front view: `data/videos/<exp>/<run>/300000/all/{agentview_image,env_render}/ep_<k>.mp4`. `<run>` names the policy's training run, for example `seed_1_bc_discovered_c16_<date>_<time>`, and its checkpoints are in `data/policy_models/<exp>/<run>/`.
- Datasets in `data/datasets/<task>_all/seed_<seed>/`, and checkpoints in `data/obs_feature_models/`, `data/symmetry_models/` and `data/policy_models/`.

### Running single steps

Each script prints every command before it runs it, on a line starting with `+`. To run one step by hand, run it from the repository root. For MIRROR on Cube Dropping with seed 1:

```bash
python -m mirror.collect_data --exp robosuite_cube_drop_all --seed 1
python -m mirror.train_obs_feature --exp robosuite_cube_drop_all --seed 1
python -m mirror.add_obs_feature --exp robosuite_cube_drop_all --seed 1
python -m mirror.train_symmetry --exp robosuite_cube_drop_mirror --seed 1
python -m mirror.eval_symmetry --exp robosuite_cube_drop_mirror --seed 1 --model discovered --invariance --group_order 256
python -m mirror.train_policy --exp robosuite_cube_drop_mirror --seed 1 --model discovered --group_order 16
python -m mirror.train_policy --exp robosuite_cube_drop_mirror --seed 1 --model discovered --group_order 16 --eval
```

- The pretraining steps take the data-collection config (`--exp <task>_all`); the later steps take a symmetry config.
- Every entry point documents its options with `--help`.
- `mirror.train_policy --eval` evaluates the newest training run that saved the requested step (`--checkpoint_step`, by default the final step).
- `mirror.eval_symmetry --step <k>` evaluates an earlier checkpoint of a symmetry model; checkpoints are saved every 2,000 steps.
- `python -m mirror.run_behavior_policy --exp robosuite_cube_drop --seed 1` shows the scripted controller of a task in a window.

## Weights & Biases

The three trainers (`mirror.train_obs_feature`, `mirror.train_symmetry` and `mirror.train_policy`) log losses, evaluation metrics and visualizations to Weights & Biases. The mode comes from the `WANDB_MODE` environment variable:

- Unset (the default): offline. Runs are written to `wandb/` in the repository root, and no account or login is needed. To upload them later, run `wandb sync wandb/offline-run-*`.
- `WANDB_MODE=online`: logs to W&B while the run goes. Run `wandb login` first.
- `WANDB_MODE=disabled`: no logging.

The W&B projects are named `obs_feature_<exp>`, `symmetry_<exp>` and `policy_<exp>`. The results in `evaluation_results/` do not depend on W&B.

## Configuration

The configs are YAML files in `configs/`. Each file names its parent with `inherit:`, and its values override the parent's, key by key:

```
configs/symmetry/<task>_<variant>.yaml       symmetry model: checkpoint path, groups, loss weights
└─ configs/data_collection/<task>_all.yaml   datasets, image observations, image-autoencoder path
   └─ configs/behavior/<task>.yaml           scripted controller and its state observations
      └─ configs/basic/<task>.yaml           task: environment, episode length, camera, reward size, w_reg
         └─ configs/basic/base.yaml          settings shared by every task
```

`<variant>` is one of `mirror`, `symgan`, `laligan`, `mirror_wo_adv`, `mirror_wo_id`, `mirror_wo_comp` and `mirror_wo_inv`.

Paths in the configs contain two tokens: `RANDOM_SEED` becomes `seed_<seed>`, and `CHECKPOINT_STEP` becomes the checkpoint step.

| Key | Meaning |
|---|---|
| `basic.env_spec` | the environment, as `package.module:ATTRIBUTE` naming an `EnvSpec`, for example `envs.robosuite:CUBE_DROP` |
| `basic.train_dataset_size`, `basic.eval_dataset_size` | transitions per dataset: 100,000 and 10,000 |
| `basic.obs_feature_checkpoint` | image-autoencoder checkpoint used by the later steps: 100,000 |
| `basic.symmetry_checkpoint` | symmetry-model checkpoint used for evaluation and EBC: 100,000 |
| `basic.num_equiv_obs`, `basic.num_invar_obs` | latent observation: 16 two-dimensional blocks that the group rotates, and 32 invariant dimensions |
| `basic.num_equiv_action`, `basic.num_invar_action` | latent action: 4 rotated blocks and 8 invariant dimensions |
| `basic.reward_dim` | number of reward terms in each transition |
| `env` | keyword arguments of the environment; `env.observation_modes` names the observations that the models use |
| `env.horizon`, `env.camera_*` | episode length in control steps, and the camera pose |
| `env.task_names` | range of the initial yaw angle; `["all"]` draws it from the whole circle |
| `obs_raw_autoencoder`, `obs_feature_train` | image autoencoder and its training: Adam with learning rate 2e-4, batch size 32, 100,000 steps |
| `obs_autoencoder`, `action_autoencoder` | latent observation and action autoencoders |
| `group_train.group`, `group_eval.group` | `so2`, the group whose action is learned, and `c8`, used for the evaluations during training |
| `symmetry_train` | stage 2 training: the loss weights `w_adv`, `w_id`, `w_comp` and `w_inv`; `w_reg`, the weight of the nontriviality regularizers (0.1 for Hammer Lifting, 0.01 for the other tasks); `lr_autoencoder` 1e-4; `batch_size` 4096; `num_steps` 100,000 |
| `device` (optional, top level) | PyTorch device; the default `cuda` falls back to the CPU when CUDA is unavailable |

The behavior-cloning settings are in the code: 300,000 steps, batch size 128 and a checkpoint every 10,000 steps in `mirror/train_policy.py`, Adam with learning rate 3e-4 in `mirror/policies/bc_trainer.py`, and the MLP width of 64 in `mirror/policies/frame_average.py`.

`--debug` replaces several of these values for smoke tests: 1,000 transitions per dataset, one step for the image autoencoder and for the symmetry model, 10 policy-training steps, 20 evaluation episodes, and C8 and C4 for the symmetry scores.

## Repository layout

```
mirror/                    the method; imports no simulator
  collect_data.py            entry points, run as python -m mirror.<name>: data collection,
  train_obs_feature.py         stage 1 (image autoencoder), adding its features to the datasets,
  add_obs_feature.py           stage 2 (symmetry discovery), symmetry evaluation, policy
  train_symmetry.py            training and evaluation, and the scripted-controller viewer
  eval_symmetry.py
  train_policy.py
  run_behavior_policy.py
  envs/                    the environment interface: EnvSpec, vectorized environments, FrameSkip
  data/                    data collector (HDF5) and datasets
  networks/                autoencoders, discriminator, SO(2) and C_n groups, model loading, normalizers
  symmetry/                stage 1 and stage 2 trainers, evaluation helpers
    extractors/            group actions: learned (discovered.py), ExSym (exsym.py), none (trivial.py)
  policies/                behavior cloning, frame-averaged policy, ResNet backbone
  utils/                   configs, run setup, tensors, schedules, visualization
envs/
  robosuite/               the paper's four tasks; __init__.py defines one EnvSpec per task
    env_factory.py         robot, controller and wrappers of every task
    tasks/                 task environments: base.py and one file per task
    objects/               drawer, hammer and pot models
    scripted_policies/     scripted controllers (finite-state machines)
configs/
  basic/                   base.yaml (shared settings) and one file per task
  behavior/                scripted controllers and their state observations
  data_collection/         <task>_all.yaml: datasets and image observations, shared by every method
  symmetry/                one file per task and symmetry model (mirror, symgan, laligan, mirror_wo_*)
scripts/
  train_*.sh               pipeline scripts; train_common.sh holds their shared helpers
  eval_frame_average.sh, zip_results.sh
tests/                     unit tests (pytest)
assets/                    the animation at the top of this README
requirements.txt, environment.yml, CITATION.cff, LICENSE, licenses/, THIRD_PARTY_NOTICES.md
```

Running the code creates three git-ignored folders: `data/` (datasets, checkpoints and videos), `evaluation_results/` (success rates, symmetry scores and images) and `wandb/` (W&B runs).

## Using MIRROR with your own environment

The method in `mirror/` never imports a simulator. It reaches an environment through an `EnvSpec` (`mirror/envs/spec.py`), and a config names the spec in `basic.env_spec`. The four tasks of the paper are connected this way in `envs/robosuite/__init__.py`, and `tests/test_env_interface.py` connects a small toy environment in a few lines.

1. Write a function that builds one [Gymnasium](https://gymnasium.farama.org) environment, `make_env(env_kwargs, seed, render)`. MIRROR runs several of them in parallel worker processes and seeds environment `i` with `seed * 100 + i`. `env_kwargs` is the `env` section of the config. The environment must:
   - return a `Dict` observation with one entry per name in `env_kwargs["observation_modes"]`: images as `(C, H, W)` arrays of 8-bit RGB values, other observations as vectors;
   - take actions from a one-dimensional `Box`;
   - put the reward terms of each step in `info["reward_values"]`, a vector of `basic.reward_dim` numbers, and whether the task is solved in `info["success"]`;
   - have the methods `get_task_names()`, `set_task_names(names)`, `get_task_weights()` and `set_task_weights(weights)`. An environment with a single variant can return `["all"]` and `[1.0]` and ignore the setters;
   - accept `terminate_when_success` in `env_kwargs`;
   - with `render=True`, return the observations and rendered frames of the intermediate simulator steps in `info["skipped_obs"]` and `info["rendered_images"]`, for the videos. Wrapping the environment in `mirror.envs.FrameSkip` does this.
2. Define the spec in a module that can be imported from the repository root, for example `my_envs/push.py`:

   ```python
   from mirror.envs import EnvSpec

   PUSH = EnvSpec(
       name="push",
       make_env=make_env,                  # the function of step 1
       action_labels=["dx", "dy"],         # one label per action component, for plots
       visualize_obs=visualize_obs,        # dict of observations -> dict of RGB images
       make_behavior_policy=PushPolicy,    # PushPolicy(num_envs).get_action(obs) -> actions
   )
   ```

   `make_behavior_policy` is needed only to collect data with `mirror.collect_data`. `ground_truth_observation_modes` lists observations that data collection saves for analysis but the models never use, such as the task yaw angle of the robosuite tasks.
3. Write configs for the environment as for a robosuite task: a `configs/basic/<task>.yaml` that inherits `configs/basic/base.yaml` and sets `basic.env_spec: "my_envs.push:PUSH"`, `basic.reward_dim` and the `env` keyword arguments, then a `configs/behavior/<task>.yaml`, a `configs/data_collection/<task>_all.yaml` and the `configs/symmetry/<task>_mirror.yaml` that inherit it (see [Configuration](#configuration)). `obs_raw_autoencoder`, `obs_feature_train` and `obs_raw_normalizer` in `base.yaml` are keyed by observation name; add entries for your image observations if they are not named `agentview_image`.
4. Run the steps of [Running single steps](#running-single-steps) with your experiment names. The shell scripts accept only the paper's tasks.

## Troubleshooting

- **robosuite warnings on import** (`No private macro file found`, `Could not import robosuite_models`, `Could not load the mink-based whole-body IK`): harmless.
- **`MUJOCO_EGL_DEVICE_ID needs to be set to one of the device id specified in CUDA_VISIBLE_DEVICES`:** set `MUJOCO_EGL_DEVICE_ID` to one of the ids in `CUDA_VISIBLE_DEVICES`, or unset it.
- **`The MUJOCO_EGL_DEVICE_ID environment variable must be an integer between 0 and ...`:** often caused by `CUDA_VISIBLE_DEVICES=-1`. To keep PyTorch on the CPU, set `CUDA_VISIBLE_DEVICES=` (empty) instead.
- **`No BC run for exp=..., seed=..., run=... saved step 300000`:** `--eval` found no training run of that experiment, model and seed that reached the step. Train the policy first, or choose a saved step with `--checkpoint_step`.
- **PyTorch stops with an error that mentions `CUBLAS_WORKSPACE_CONFIG`:** the entry points turn on PyTorch's deterministic algorithms. Run `export CUBLAS_WORKSPACE_CONFIG=:4096:8` first.
- **The ResNet-18 download fails:** see [System requirements](#system-requirements).
- **`CondaToSNonInteractiveError`:** see [Installation](#installation).

## License

Unless a file says otherwise, the code is released under the MIT License ([LICENSE](LICENSE)). Some files contain third-party code and keep their original licenses: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists them, and [licenses/](licenses/) holds the full license texts.

- **MimicGen, NVIDIA Source Code License (non-commercial use only).** The drawer task files `envs/robosuite/tasks/drawer_close.py`, `envs/robosuite/tasks/drawer_open.py`, `envs/robosuite/objects/drawer.py` and `envs/robosuite/objects/assets/drawer.xml` are derived from [MimicGen](https://github.com/NVlabs/mimicgen). They may be used only non-commercially, which the license defines as for research or evaluation purposes, and the MIT License does not apply to them. Only the Drawer Opening and Drawer Closing tasks are subject to this license: the Cube Dropping and Hammer Lifting tasks and the MIRROR method never import these files.
- **robosuite (MIT).** Parts of `envs/robosuite/tasks/base.py`, `cube_drop.py` and `hammer_lift.py` are adapted from [robosuite](https://github.com/ARISE-Initiative/robosuite) v1.5.1.
- **robosuite-task-zoo (MIT).** `envs/robosuite/objects/pot.py` comes from [robosuite-task-zoo](https://github.com/ARISE-Initiative/robosuite-task-zoo), and MimicGen's `drawer.xml` is based on its cabinet model.
- **Gymnasium (MIT).** `mirror/envs/wrappers.py` is adapted from a [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) wrapper.
- **taming-transformers (MIT).** `calculate_adaptive_weight` in `mirror/symmetry/obs_feature_trainer.py` is adapted from [taming-transformers](https://github.com/CompVis/taming-transformers).

The SymGAN and LaLiGAN baselines are implemented in this codebase as loss variants of MIRROR and contain no code from the original implementations.

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{liu2026mirror,
  title         = {{MIRROR}: Reflecting Hidden Symmetries from Offline Robot Interaction Data},
  author        = {Liu, Shiqi and Yao, Yihang and Huang, Peide and Xu, Mengdi and Zhao, Ding},
  booktitle     = {Conference on Robot Learning (CoRL)},
  year          = {2026},
  eprint        = {2610.17422},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.17422},
}
```

`CITATION.cff` holds the same reference in machine-readable form.

## Acknowledgements

The simulated tasks are built on [robosuite](https://github.com/ARISE-Initiative/robosuite) and MuJoCo. The drawer model and parts of the drawer tasks come from [MimicGen](https://github.com/NVlabs/mimicgen), which adapted the cabinet model of [robosuite-task-zoo](https://github.com/ARISE-Initiative/robosuite-task-zoo); the pot of Cube Dropping also comes from robosuite-task-zoo. The frame-skip wrapper is adapted from Gymnasium, and the adaptive weight of the image autoencoder's adversarial loss from taming-transformers.

The SymGAN and LaLiGAN baselines adapt the objectives of earlier symmetry-discovery methods to MIRROR's model. If you use them, please also cite the original papers:

- SymGAN: K. Desai, B. Nachman and J. Thaler, "Symmetry discovery with deep learning", Physical Review D, 2022; J. Yang, R. Walters, N. Dehmamy and R. Yu, "Generative adversarial symmetry discovery" (LieGAN), ICML 2023; and Liu et al., 2025, arXiv:2509.23003.
- LaLiGAN: J. Yang, N. Dehmamy, R. Walters and R. Yu, "Latent space symmetry discovery", ICML 2024.

The other baselines and the policies build on:

- ExSym: D. Wang et al., "The surprising effectiveness of equivariant models in domains with latent symmetry", ICLR 2023.
- Frame averaging: O. Puny et al., "Frame averaging for invariant and equivariant network design", ICLR 2022.
- robosuite: Y. Zhu et al., "robosuite: A modular simulation framework and benchmark for robot learning", arXiv:2009.12293, 2020.
- MimicGen: A. Mandlekar et al., "MimicGen: A data generation system for scalable robot learning using human demonstrations", CoRL 2023.
