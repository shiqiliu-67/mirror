"""Evaluate a learned symmetry (``--model discovered``) or the ExSym symmetry (``--model exsym``).

Example::

    python -m mirror.eval_symmetry --exp robosuite_drawer_open_mirror --seed 1 --invariance --group_order 256

Modes (at least one is required):

* ``--invariance``: sliced Wasserstein and L2 distances between the evaluation set D
  and its transform gD, for every element g of the cyclic group C_n.
* ``--invertibility``: L2 distance between x and g^-1(g(x)).
* ``--compatibility``: composition error between (hg)D and h(gD), saved as a heatmap.
* ``--visualize``: images of transformed observations and actions.

Results are written under ``evaluation_results/`` and images under
``evaluation_results/images/``, in a folder that mirrors the model path.
"""

import argparse
import os
from copy import deepcopy

import cv2
import matplotlib.pyplot as plt
import numpy as np
import ot
import seaborn as sns
import torch
from scipy.ndimage import zoom
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from mirror.policies.backbone import build_default_backbone
from mirror.symmetry.evaluation import (
    build_invariance_evaluation_dataset,
    build_compatibility_evaluation_dataset,
    build_invertibility_evaluation_dataset,
)
from mirror.symmetry.extractors.exsym import (
    ActionExSymConstructor,
    ActionExSymCompatibilityConstructor,
    ActionExSymInverter,
    ObsExSymExtractor,
    ObsExSymCompatibilityExtractor,
    ObsExSymInverter,
)
from mirror.symmetry.extractors.discovered import (
    ActionDiscoveredConstructor,
    ActionDiscoveredCompatibilityConstructor,
    ActionDiscoveredInverter,
    ObsDiscoveredExtractor,
    ObsDiscoveredCompatibilityExtractor,
    ObsDiscoveredInverter,
)
from mirror.data.datasets import PolicyDataset, SymmetryEvalDataset
from mirror.envs import build_vec_env, load_env_spec
from mirror.networks.factory import (
    load_action_autoencoder,
    load_generator,
    load_obs_autoencoder,
    load_obs_raw_autoencoder,
)
from mirror.networks.normalizers import configure_latent_normalizers
from mirror.utils.config import (
    load_yaml_config,
    resolve_seed_path,
    resolve_checkpoint_path,
    select_train_dataset_config,
    get_debug_config,
)
from mirror.utils.runtime import setup_runtime
from mirror.utils.tensor import to_numpy, to_tensor
from mirror.utils.colors import FIGURE_COLOR_PALETTE


EVAL_MODEL_CHOICES = ("discovered", "exsym")


def parse_args() -> argparse.Namespace:
    """Parse command line options for latent symmetry evaluation.

    Returns:
        Parsed command line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate a learned symmetry or the hand-designed ExSym symmetry on latent MDP transitions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Experiment/config selection.
    experiment_args = parser.add_argument_group("experiment")
    experiment_args.add_argument(
        "--exp",
        type=str,
        required=True,
        metavar="NAME",
        help="Experiment config name under configs/symmetry, without the .yaml suffix.",
    )
    experiment_args.add_argument(
        "--seed",
        type=int,
        required=True,
        metavar="INT",
        help=(
            "Random seed. Selects the seed_<seed> dataset and checkpoint folders "
            "and seeds the sliced Wasserstein projections."
        ),
    )

    # Symmetry model/checkpoint selection.
    model_args = parser.add_argument_group("model")
    model_args.add_argument(
        "--model",
        type=str,
        default="discovered",
        choices=EVAL_MODEL_CHOICES,
        help=(
            "Symmetry to evaluate: discovered is the symmetry learned for --exp "
            "(MIRROR, SymGAN or LaLiGAN); exsym is the hand-designed image-rotation "
            "symmetry (ExSym)."
        ),
    )
    model_args.add_argument(
        "--step",
        type=int,
        default=-1,
        metavar="INT",
        help="Checkpoint step to evaluate. Use -1 for the config checkpoint.",
    )
    model_args.add_argument(
        "--group_order",
        type=int,
        default=4,
        metavar="INT",
        help=(
            "Order n of the cyclic group C_n whose elements are evaluated. "
            "A negative value uses the group_eval group of the config."
        ),
    )

    # Evaluation modes.
    evaluation_args = parser.add_argument_group("evaluation")
    evaluation_args.add_argument(
        "--replot",
        action="store_true",
        help=(
            "Re-plot the figures saved by an earlier --invariance or --compatibility run instead of "
            "recomputing them. Has no effect on --invertibility or --visualize."
        ),
    )
    evaluation_args.add_argument(
        "--invariance",
        action="store_true",
        help="Evaluate the distance between D and gD.",
    )
    evaluation_args.add_argument(
        "--compatibility",
        action="store_true",
        help="Evaluate consistency between hgD and h(gD).",
    )
    evaluation_args.add_argument(
        "--invertibility",
        action="store_true",
        help="Evaluate reconstruction distance between x and g_inv(g(x)).",
    )
    evaluation_args.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize the group action on observations and actions.",
    )

    # Runtime controls.
    runtime_args = parser.add_argument_group("runtime")
    runtime_args.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Quick smoke test: evaluate the step-0 checkpoints written by --debug "
            "training runs and take normalizer statistics from the eval dataset."
        ),
    )
    return parser.parse_args()


def validate_args(args):
    """Validate the selected evaluation modes.

    Args:
        args: Parsed command line arguments from :func:`parse_args`.

    Raises:
        ValueError: If no evaluation mode is selected or visualization is
            combined with metric modes.
    """
    if not any((args.invariance, args.compatibility, args.invertibility, args.visualize)):
        raise ValueError("At least one of --invariance or --compatibility or --invertibility or --visualize must be specified.")

    if args.visualize:
        if any((args.invariance, args.compatibility, args.invertibility)):
            raise ValueError("--visualize cannot be combined with --invariance, --compatibility, or --invertibility.")


def apply_step_override(config, step):
    """Override the symmetry checkpoint path when a step is provided.

    Args:
        config: Experiment configuration to modify in place.
        step: Checkpoint step. Negative values leave the config unchanged.
    """
    if step < 0:
        return
    config["basic"]["symmetry_checkpoint"] = step

def get_eval_root_dir(config, seed, checkpoint):
    """Build the root directory for evaluation artifacts.

    Args:
        config: Experiment configuration.
        seed: Random seed used to resolve templated paths.
        checkpoint: Checkpoint step used to resolve templated paths.

    Returns:
        Filesystem path under ``evaluation_results`` for this run.
    """
    eval_root_dir = config["basic"]["symmetry_model"]
    eval_root_dir = eval_root_dir.replace("data/", "evaluation_results/")
    eval_root_dir = resolve_seed_path(eval_root_dir, seed)
    eval_root_dir = resolve_checkpoint_path(eval_root_dir, checkpoint)
    return eval_root_dir


def make_eval_dirs(eval_root_dir, model_name, group_order, mode):
    """Create output directories for one evaluation mode.

    Args:
        eval_root_dir: Root evaluation directory for the run.
        model_name: Evaluation model name, such as ``discovered`` or
            ``exsym``.
        group_order: Order of the cyclic evaluation group.
        mode: Evaluation mode name.

    Returns:
        Tuple containing the data artifact directory and image directory.
    """
    save_dir = os.path.join(eval_root_dir, f"{model_name}/c{group_order}/{mode}")
    image_dir = save_dir.replace("evaluation_results", "evaluation_results/images")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)
    return save_dir, image_dir


def concatenate_transition_features(obs, action, obs_next, rewards):
    """Concatenate transition components into one feature matrix.

    Args:
        obs: Encoded current observations with shape ``(N, D_obs)``.
        action: Actions with shape ``(N, D_action)``.
        obs_next: Encoded next observations with shape ``(N, D_obs)``.
        rewards: Reward values with shape ``(N, D_reward)``.

    Returns:
        Concatenated transition matrix with all features along axis 1.
    """
    return np.concatenate([obs, action, obs_next, rewards], axis=1)


def compute_pca_projection(xs, xt):
    """Project two transition sets into a shared two-dimensional PCA space.

    Args:
        xs: First transition feature matrix.
        xt: Second transition feature matrix.

    Returns:
        Tuple of projected matrices corresponding to ``xs`` and ``xt``.
    """
    features = np.vstack([xs, xt])
    y = np.array([0] * len(xs) + [1] * len(xt))

    features_scaled = StandardScaler().fit_transform(features)
    projected = PCA(n_components=2, random_state=0).fit_transform(features_scaled)
    projected_source = projected[y == 0]
    projected_target = projected[y == 1]
    return projected_source, projected_target


def save_pca_plot(zs, zt, save_path):
    """Save a PCA scatter plot comparing real and transformed samples.

    Args:
        zs: PCA coordinates for the evaluation samples.
        zt: PCA coordinates for the generated samples.
        save_path: Destination path.
    """
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(
        zs[:, 0],
        zs[:, 1],
        s=10,
        alpha=0.5,
        color=FIGURE_COLOR_PALETTE[2],
        label="Evaluation Set",
    )
    ax.scatter(
        zt[:, 0],
        zt[:, 1],
        s=10,
        alpha=0.5,
        color=FIGURE_COLOR_PALETTE[5],
        label="Generated Set",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(bottom=False, left=False)
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def save_invariance_pca_results(save_dir, pca_results):
    """Save cached PCA projections for ``gD`` evaluation.

    Args:
        save_dir: Directory where artifacts are saved.
        pca_results: Mapping of group keys and PCA arrays to save.
    """
    np.savez_compressed(os.path.join(save_dir, "pca_results.npz"), **pca_results)


def load_invariance_pca_results(save_dir):
    """Load cached PCA projections for ``gD`` evaluation.

    Args:
        save_dir: Directory where artifacts are saved.

    Returns:
        Loaded PCA result archive.
    """
    return np.load(os.path.join(save_dir, "pca_results.npz"))


def build_compatibility_axis_labels(order, axis_name):
    """Build heatmap labels for repeated group composition powers.

    Args:
        order: Order of the finite cyclic group.
        axis_name: Label prefix for the heatmap axis.

    Returns:
        Matplotlib-ready labels for the group elements.
    """
    labels = []
    for i in range(order):
        if i == 0:
            suffix = "e"
        elif i == 1:
            suffix = "h"
        else:
            suffix = f"h^{i}"
        labels.append(f"${axis_name}={suffix}$")
    return labels


def plot_compatibility_heatmaps(heatmap_data, image_dir):
    """Plot heatmap views for the ``hgD`` versus ``h(gD)`` metric.

    Args:
        heatmap_data: Pairwise composition error matrix.
        image_dir: Directory where image artifacts are saved.
    """
    order = heatmap_data.shape[0]
    label_g1 = build_compatibility_axis_labels(order, "g_1")
    label_g2 = build_compatibility_axis_labels(order, "g_2")

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0,
        vmax=10.0,
        xticklabels=label_g2,
        yticklabels=label_g1,
    )
    plt.savefig(os.path.join(image_dir, "compatibility_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()

    heightmap_dense = zoom(heatmap_data, zoom=(100, 100), order=3)
    plt.figure(figsize=(5, 4))
    im = plt.imshow(
        heightmap_dense,
        origin="lower",
        extent=[0, 361, 0, 361],
        cmap="YlGnBu",
        aspect="auto",
        vmin=0,
        vmax=10.0,
    )
    plt.colorbar(im)
    plt.xlabel(r"$g_2 \in SO(2)$")
    plt.ylabel(r"$g_1 \in SO(2)$")
    plt.xticks([0, 90, 180, 270, 360], ["0°", "90°", "180°", "270°", "360°"])
    plt.yticks([0, 90, 180, 270, 360], ["0°", "90°", "180°", "270°", "360°"])
    plt.savefig(
        os.path.join(image_dir, "compatibility_heatmap_dense.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def save_compatibility_results(save_dir, heatmap_data):
    """Save cached heatmap data for the ``compatibility`` evaluation mode.

    Args:
        save_dir: Directory where artifacts are saved.
        heatmap_data: Pairwise composition error matrix.
    """
    np.savez_compressed(
        os.path.join(save_dir, "compatibility.npz"),
        heatmap_data=heatmap_data,
        order=np.array([heatmap_data.shape[0]], dtype=np.int64),
    )


def load_compatibility_results(save_dir):
    """Load cached heatmap data for the ``compatibility`` evaluation mode.

    Args:
        save_dir: Directory where artifacts are saved.

    Returns:
        Loaded heatmap result archive.
    """
    return np.load(os.path.join(save_dir, "compatibility.npz"))


def build_extractors(config, model_name, obs_raw_space, action_dim, generator, device, use_backbone):
    """Build symmetry extractors, constructors, and inverters.

    Args:
        config: Experiment configuration.
        model_name: Symmetry backend to evaluate.
        obs_raw_space: Observation space for raw observations.
        action_dim: Dimension of the environment action space.
        generator: Group generator used to enumerate transformations.
        device: Torch device used for tensors and modules.
        use_backbone: Whether to wrap raw observations with the visual
            backbone before transformation.

    Returns:
        Dictionary containing autoencoders and transformation modules.

    Raises:
        ValueError: If ``model_name`` is not a supported evaluation backend.
    """
    basic_config = config["basic"]

    if not use_backbone:
        backbone = None
    else:
        backbone = build_default_backbone(obs_raw_space, scales=(0.5,))

    if model_name == "discovered":
        print("Evaluating the discovered symmetry")
        obs_raw_autoencoder = load_obs_raw_autoencoder(config, obs_space=obs_raw_space, load_checkpoint=True)
        obs_autoencoder = load_obs_autoencoder(config, obs_dim=obs_raw_autoencoder.latent_dim, load_checkpoint=True)
        action_autoencoder = load_action_autoencoder(config, action_dim=action_dim, load_checkpoint=True)

        obs_kwargs = {
            "backbone": backbone,
            "obs_raw_autoencoder": obs_raw_autoencoder,
            "obs_autoencoder": obs_autoencoder,
            "action_autoencoder": action_autoencoder,
            "generator": generator,
            "lie_dim": basic_config["lie_dim"],
            "num_equiv_obs": basic_config["num_equiv_obs"],
            "device": device,
            "include_trivial_features": True,
        }
        action_kwargs = {
            "action_autoencoder": action_autoencoder,
            "generator": generator,
            "num_equiv_action": basic_config["num_equiv_action"],
            "lie_dim": basic_config["lie_dim"],
            "device": device,
            "include_trivial_features": True,
        }
        return {
            "obs_raw_autoencoder": obs_raw_autoencoder,
            "obs_autoencoder": obs_autoencoder,
            "action_autoencoder": action_autoencoder,
            "obs_extractor": ObsDiscoveredExtractor(**obs_kwargs),
            "obs_inverter": ObsDiscoveredInverter(**obs_kwargs),
            "action_constructor": ActionDiscoveredConstructor(**action_kwargs),
            "action_inverter": ActionDiscoveredInverter(
                action_autoencoder=action_autoencoder,
                generator=generator,
                num_equiv_action=basic_config["num_equiv_action"],
                lie_dim=basic_config["lie_dim"],
                include_trivial_features=True,
            ),
            "obs_compatibility_extractor": ObsDiscoveredCompatibilityExtractor(**obs_kwargs),
            "action_compatibility_constructor": ActionDiscoveredCompatibilityConstructor(**action_kwargs),
        }

    if model_name == "exsym":
        print("Evaluating the ExSym symmetry")
        obs_kwargs = {
            "backbone": backbone,
            "generator": generator,
            "device": device,
            "include_trivial_features": True,
        }
        action_kwargs = {
            "generator": generator,
            "device": device,
            "include_trivial_features": True,
        }
        return {
            "obs_raw_autoencoder": None,
            "obs_autoencoder": None,
            "action_autoencoder": None,
            "obs_extractor": ObsExSymExtractor(**obs_kwargs),
            "obs_inverter": ObsExSymInverter(**obs_kwargs),
            "action_constructor": ActionExSymConstructor(**action_kwargs),
            "action_inverter": ActionExSymInverter(
                generator=generator,
                include_trivial_features=True,
            ),
            "obs_compatibility_extractor": ObsExSymCompatibilityExtractor(**obs_kwargs),
            "action_compatibility_constructor": ActionExSymCompatibilityConstructor(**action_kwargs),
        }

    raise ValueError(f"Invalid model type '{model_name}'. Choose 'discovered' or 'exsym'")


def build_eval_dataset(dataset_config, obs_modes, seed):
    """Build the MDP symmetry dataset used for metrics.

    Args:
        dataset_config: Dataset configuration with a templated HDF5 path.
        obs_modes: Observation modes to read from the dataset.
        seed: Random seed.

    Returns:
        Dataset that yields raw transitions for symmetry evaluation.
    """
    return SymmetryEvalDataset(
        hdf5_path=resolve_seed_path(dataset_config["path"], seed),
        observation_modes=obs_modes,
    )


def build_eval_env_context(config, seed):
    """Create evaluation and visualization environments.

    Args:
        config: Experiment configuration.
        seed: Random seed used when constructing environments.

    Returns:
        Dictionary with environments, observation modes, spaces, and action
        dimensionality.
    """
    basic_config = config["basic"]
    env_config = deepcopy(config["env"])
    env_config["terminate_when_success"] = True
    obs_modes = env_config["observation_modes"]

    env_spec = load_env_spec(basic_config["env_spec"])
    eval_env = build_vec_env(env_spec, num_envs=1, seed=seed, env_kwargs=env_config)

    vis_env_kwargs = deepcopy(env_config)
    vis_env_kwargs["terminate_when_success"] = False
    vis_env = build_vec_env(
        env_spec,
        num_envs=1,
        seed=seed,
        env_kwargs=vis_env_kwargs,
        render=True,
    )

    action_space = eval_env.action_space
    return {
        "obs_modes": obs_modes,
        "eval_env": eval_env,
        "vis_env": vis_env,
        "obs_raw_space": eval_env.observation_space,
        "action_space": action_space,
        "action_dim": action_space.shape[0],
    }


def build_eval_generator(config, group_order):
    """Load the group generator for evaluation.

    Args:
        config: Experiment configuration.
        group_order: Requested cyclic group order. Negative values keep the
            configured group.

    Returns:
        Group generator instance configured for evaluation.
    """
    group_eval_config = deepcopy(config["group_eval"])
    if group_order >= 0:
        group_eval_config["group"] = f"c{group_order}"
    return load_generator(group_eval_config)


def prepare_evaluation_artifacts(
    args,
    config,
    seed,
    device,
    obs_modes,
    obs_raw_space,
    action_space,
    action_dim,
    eval_generator,
):
    """Prepare shared modules, datasets, and visualizers for evaluation.

    Args:
        args: Parsed command line arguments.
        config: Experiment configuration.
        seed: Random seed.
        device: Torch device used for tensors and modules.
        obs_modes: Observation modes used by the environments and datasets.
        obs_raw_space: Raw observation space from the environment.
        action_space: Environment action space.
        action_dim: Dimension of the action vector.
        eval_generator: Group generator used for evaluation.

    Returns:
        Dictionary containing transformation components, evaluation dataset,
        and visualization functions.
    """
    components = build_extractors(
        config=config,
        model_name=args.model,
        obs_raw_space=obs_raw_space,
        action_dim=action_dim,
        generator=eval_generator,
        device=device,
        use_backbone=not args.visualize,
    )

    train_dataset_config = select_train_dataset_config(
        config,
        args.debug,
        debug_message="Debug mode: using eval datasets for training",
    )
    raw_dataset = PolicyDataset(
        hdf5_path=resolve_seed_path(train_dataset_config["path"], seed),
        observation_modes=obs_modes,
        portion=1.0,
        preload=False,
    )

    if args.model == "discovered":
        configure_latent_normalizers(
            config=config,
            stats_dataset=raw_dataset,
            obs_modes=obs_modes,
            obs_raw_space=obs_raw_space,
            action_space=action_space,
            obs_raw_autoencoder=components["obs_raw_autoencoder"],
            obs_autoencoder=components["obs_autoencoder"],
            action_autoencoder=components["action_autoencoder"],
        )

    env_spec = load_env_spec(config["basic"]["env_spec"])
    return {
        "components": components,
        "eval_dataset": build_eval_dataset(config["eval_dataset"], obs_modes, seed),
        "obs_raw_visualizer": env_spec.visualize_obs,
        "action_visualizer": env_spec.visualize_action,
    }


def run_invariance_evaluation(
    args,
    eval_root_dir,
    group_order,
    eval_dataset,
    obs_extractor,
    action_constructor,
    eval_generator,
    device,
    seed,
):
    """Evaluate distribution distance between ``D`` and ``gD``.

    Args:
        args: Parsed command line arguments.
        eval_root_dir: Root evaluation directory for the run.
        group_order: Order of the finite evaluation group.
        eval_dataset: Dataset of transitions to transform.
        obs_extractor: Observation transformation module.
        action_constructor: Action transformation module.
        eval_generator: Group generator used to enumerate transformations.
        device: Torch device used for tensors and modules.
        seed: Seed for the random projections of the sliced Wasserstein
            distance. Every group element uses the same projections.
    """
    print("Computing distance between D and gD...")
    save_dir, image_dir = make_eval_dirs(eval_root_dir, args.model, group_order, "invariance")
    pca_dir = os.path.join(image_dir, "pca")
    os.makedirs(pca_dir, exist_ok=True)

    order = eval_generator.order

    if not args.replot:
        # Cache the transformed dataset once so repeated analysis can reuse the saved artifacts.
        outputs = build_invariance_evaluation_dataset(
            eval_dataset=eval_dataset,
            obs_extractor=obs_extractor,
            action_constructor=action_constructor,
            generator=eval_generator,
            batch_size=256,
            num_workers=0,
            device=device,
            verbose=True,
        )
        real_transition = concatenate_transition_features(
            outputs["obs_feature"],
            outputs["action"],
            outputs["obs_next_feature"],
            outputs["rewards"],
        )
        wasserstein_results = {}
        l2_results = {}
        pca_results = {
            "group_keys": np.array([eval_generator.get_idx_name(i) for i in range(order)]),
        }

        for i in range(order):
            key = eval_generator.get_idx_name(i)
            generated_transition = concatenate_transition_features(
                outputs["g_obs_feature"][f"obs_feature_{i}"],
                outputs["g_action"][f"action_{i}"],
                outputs["g_obs_next_feature"][f"obs_feature_{i}"],
                outputs["rewards"],
            )

            # Compute the l2 distance between real_transition and generated_transition as a sanity check.
            dist = np.mean(np.square(real_transition - generated_transition))
            print(f"L2 distance at {key}: {dist:.6f}")
            l2_results[key] = dist

            # Compute the sliced Wasserstein distance between real_transition and generated_transition.
            swd = ot.sliced_wasserstein_distance(
                real_transition,
                generated_transition,
                n_projections=128,
                seed=seed,
            )
            print(f"Symmetry W-dist at {key}: {swd:.6f}")
            wasserstein_results[key] = swd

            real_pca, generated_pca = compute_pca_projection(real_transition, generated_transition)
            pca_results[f"real_pca_{i}"] = real_pca
            pca_results[f"generated_pca_{i}"] = generated_pca
            save_pca_plot(
                real_pca,
                generated_pca,
                os.path.join(pca_dir, f"pca_{i}.png"),
            )

        save_invariance_pca_results(save_dir, pca_results)

        result_keys = list(wasserstein_results.keys())
        result_payload = {
            "group_keys": np.array(result_keys),
            "wasserstein_dist": np.array([wasserstein_results[key] for key in result_keys], dtype=np.float64),
        }

        result_payload["l2_dist"] = np.array([l2_results[key] for key in result_keys], dtype=np.float64)
        np.savez_compressed(os.path.join(save_dir, "invariance.npz"), **result_payload)
        return

    pca_results = load_invariance_pca_results(save_dir)
    group_keys = pca_results["group_keys"]
    for i, key in enumerate(group_keys):
        real_pca = pca_results[f"real_pca_{i}"]
        generated_pca = pca_results[f"generated_pca_{i}"]
        print(f"Replotting PCA at {key}")
        save_pca_plot(
            real_pca,
            generated_pca,
            os.path.join(pca_dir, f"pca_{i}.png"),
        )


def run_compatibility_evaluation(
    args,
    eval_root_dir,
    group_order,
    eval_dataset,
    obs_compatibility_extractor,
    action_compatibility_constructor,
    eval_generator,
    device,
):
    """Evaluate composition consistency between ``hgD`` and ``h(gD)``.

    Args:
        args: Parsed command line arguments.
        eval_root_dir: Root evaluation directory for the run.
        group_order: Order of the finite evaluation group.
        eval_dataset: Dataset of transitions to transform.
        obs_compatibility_extractor: Observation module for pairwise group actions.
        action_compatibility_constructor: Action module for pairwise group actions.
        eval_generator: Group generator used to enumerate transformations.
        device: Torch device used for tensors and modules.
    """
    print("Computing distance between hgD and h(gD)...")
    save_dir, image_dir = make_eval_dirs(eval_root_dir, args.model, group_order, "compatibility")

    if not args.replot:
        outputs = build_compatibility_evaluation_dataset(
            eval_dataset=eval_dataset,
            obs_compatibility_extractor=obs_compatibility_extractor,
            action_compatibility_constructor=action_compatibility_constructor,
            generator=eval_generator,
            batch_size=256,
            num_workers=0,
            device=device,
            verbose=True,
        )
        heatmap_data = np.zeros((eval_generator.order, eval_generator.order))
        for i in range(eval_generator.order):
            for j in range(eval_generator.order):
                xs = concatenate_transition_features(
                    outputs["h_g_obs_feature"][f"obs_feature_{i}_{j}"],
                    outputs["h_g_action"][f"action_{i}_{j}"],
                    outputs["h_g_obs_next_feature"][f"obs_feature_{i}_{j}"],
                    outputs["rewards"],
                )
                xt = concatenate_transition_features(
                    outputs["hg_obs_feature"][f"obs_feature_{i}_{j}"],
                    outputs["hg_action"][f"action_{i}_{j}"],
                    outputs["hg_obs_next_feature"][f"obs_feature_{i}_{j}"],
                    outputs["rewards"],
                )

                mse = np.mean((xs - xt) ** 2)
                print(f"Composition MSE at ({i}, {j}): {mse:.6f}")
                heatmap_data[i, j] = mse

        save_compatibility_results(save_dir, heatmap_data)
        plot_compatibility_heatmaps(heatmap_data, image_dir)
        return

    visualization_results = load_compatibility_results(save_dir)
    heatmap_data = visualization_results["heatmap_data"]
    print(f"Replotting hg visualizations for order {int(visualization_results['order'][0])}")
    plot_compatibility_heatmaps(heatmap_data, image_dir)


def run_invertibility_evaluation(
    args,
    eval_root_dir,
    group_order,
    eval_dataset,
    obs_extractor,
    action_constructor,
    obs_inverter,
    action_inverter,
    eval_generator,
    device,
):
    """Evaluate reconstruction error for ``g_inv(g(x))``.

    Args:
        args: Parsed command line arguments.
        eval_root_dir: Root evaluation directory for the run.
        group_order: Order of the finite evaluation group.
        eval_dataset: Dataset of transitions to transform.
        obs_extractor: Observation transformation module.
        action_constructor: Action transformation module.
        obs_inverter: Module that maps transformed observations back.
        action_inverter: Module that maps transformed actions back.
        eval_generator: Group generator used to enumerate transformations.
        device: Torch device used for tensors and modules.
    """
    print("Computing distance between x and g_inv(g(x))...")
    save_dir, _ = make_eval_dirs(eval_root_dir, args.model, group_order, "invertibility")

    outputs = build_invertibility_evaluation_dataset(
        eval_dataset=eval_dataset,
        obs_extractor=obs_extractor,
        action_constructor=action_constructor,
        obs_inverter=obs_inverter,
        action_inverter=action_inverter,
        generator=eval_generator,
        batch_size=256,
        num_workers=0,
        device=device,
        verbose=True,
    )

    real_transition = concatenate_transition_features(
        outputs["obs_feature"],
        outputs["action"],
        outputs["obs_next_feature"],
        outputs["rewards"],
    )
    l2_results = {}

    for i in range(eval_generator.order):
        key = eval_generator.get_idx_name(i)
        recovered_transition = concatenate_transition_features(
            outputs["g_inv_g_obs_feature"][f"obs_feature_{i}"],
            outputs["g_inv_g_action"][f"action_{i}"],
            outputs["g_inv_g_obs_next_feature"][f"obs_feature_{i}"],
            outputs["rewards"],
        )

        dist = np.mean(np.square(real_transition - recovered_transition))
        print(f"Inverse L2 distance at {key}: {dist:.6f}")
        l2_results[key] = dist

    result_keys = list(l2_results.keys())
    result_payload = {
        "group_keys": np.array(result_keys),
        "l2_dist": np.array([l2_results[key] for key in result_keys], dtype=np.float64),
    }
    np.savez_compressed(os.path.join(save_dir, "invertibility.npz"), **result_payload)


def run_group_visualization(
    eval_root_dir,
    model_name,
    group_order,
    eval_dataset,
    obs_extractor,
    action_constructor,
    obs_raw_visualizer,
    action_visualizer,
    device,
):
    """Render transformed observations and actions for qualitative checks.

    Args:
        eval_root_dir: Root evaluation directory for the run.
        model_name: Symmetry backend being visualized.
        group_order: Order of the finite evaluation group.
        eval_dataset: Dataset of transitions to visualize.
        obs_extractor: Observation transformation module.
        action_constructor: Action transformation module.
        obs_raw_visualizer: Function that converts raw observations to images.
        action_visualizer: Function that converts actions to images.
        device: Torch device used for tensors and modules.
    """
    print("Visualizing the group action on observations and actions...")
    _, image_dir = make_eval_dirs(eval_root_dir, model_name, group_order, "visualization")

    dataloader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        drop_last=False,
    )

    save_path = os.path.join(image_dir, "obs_action/")
    os.makedirs(save_path, exist_ok=True)
    idx = 0
    counter = 0
    for batch in dataloader:
        idx += 1
        if idx % 8 != 0:
            continue
        counter += 1

        batch = to_tensor(batch, device=device, dtype=torch.float32)
        obs_raw = batch["obs_raw"]
        obs_raw_next = batch["obs_raw_next"]
        action = batch["action"]

        g_obs = to_numpy(obs_extractor(obs_raw))
        g_obs_next = to_numpy(obs_extractor(obs_raw_next))
        g_action = to_numpy(action_constructor(action))

        sample_save_path = os.path.join(save_path, f"sample_{idx}/")
        os.makedirs(sample_save_path, exist_ok=True)
        idx += 1

        for k, v in g_obs.items():
            image_dict = obs_raw_visualizer(v)
            for key in image_dict:
                image = cv2.cvtColor(image_dict[key][0], cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(sample_save_path, f"obs_group_{k}_{key}.png"), image)

        for k, v in g_obs_next.items():
            image_dict = obs_raw_visualizer(v)
            for key in image_dict:
                image = cv2.cvtColor(image_dict[key][0], cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(sample_save_path, f"obs_next_group_{k}_{key}.png"), image)

        for k, v in g_action.items():
            images = action_visualizer(v)
            for key in image_dict:
                image = cv2.cvtColor(images[0], cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(sample_save_path, f"action_group_{k}_{key}.png"), image)

        if counter > 60:
            break


def main():
    """Run the selected evaluation modes for one experiment and seed."""
    args = parse_args()
    validate_args(args)

    config = load_yaml_config(f"configs/symmetry/{args.exp}.yaml")
    if args.debug:
        config = get_debug_config(config)

    apply_step_override(config, args.step)

    seed, device = setup_runtime(config, args.seed)
    checkpoint = config["basic"]["symmetry_checkpoint"] if args.step < 0 else args.step
    eval_root_dir = get_eval_root_dir(config, seed, checkpoint)

    env_context = build_eval_env_context(config, seed)
    eval_generator = build_eval_generator(config, args.group_order)
    group_order = eval_generator.order

    artifacts = prepare_evaluation_artifacts(
        args=args,
        config=config,
        seed=seed,
        device=device,
        obs_modes=env_context["obs_modes"],
        obs_raw_space=env_context["obs_raw_space"],
        action_space=env_context["action_space"],
        action_dim=env_context["action_dim"],
        eval_generator=eval_generator,
    )
    components = artifacts["components"]

    if args.invariance:
        run_invariance_evaluation(
            args=args,
            eval_root_dir=eval_root_dir,
            group_order=group_order,
            eval_dataset=artifacts["eval_dataset"],
            obs_extractor=components["obs_extractor"],
            action_constructor=components["action_constructor"],
            eval_generator=eval_generator,
            device=device,
            seed=seed,
        )

    if args.compatibility:
        run_compatibility_evaluation(
            args=args,
            eval_root_dir=eval_root_dir,
            group_order=group_order,
            eval_dataset=artifacts["eval_dataset"],
            obs_compatibility_extractor=components["obs_compatibility_extractor"],
            action_compatibility_constructor=components["action_compatibility_constructor"],
            eval_generator=eval_generator,
            device=device,
        )

    if args.invertibility:
        run_invertibility_evaluation(
            args=args,
            eval_root_dir=eval_root_dir,
            group_order=group_order,
            eval_dataset=artifacts["eval_dataset"],
            obs_extractor=components["obs_extractor"],
            action_constructor=components["action_constructor"],
            obs_inverter=components["obs_inverter"],
            action_inverter=components["action_inverter"],
            eval_generator=eval_generator,
            device=device,
        )

    if args.visualize:
        run_group_visualization(
            eval_root_dir=eval_root_dir,
            model_name=args.model,
            group_order=group_order,
            eval_dataset=artifacts["eval_dataset"],
            obs_extractor=components["obs_extractor"],
            action_constructor=components["action_constructor"],
            obs_raw_visualizer=artifacts["obs_raw_visualizer"],
            action_visualizer=artifacts["action_visualizer"],
            device=device,
        )


if __name__ == "__main__":
    main()
