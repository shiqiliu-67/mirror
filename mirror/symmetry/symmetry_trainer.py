"""Trainer for stage 2 of MIRROR: learning a latent MDP symmetry."""

# Standard library imports.
import os
from datetime import datetime
from typing import Optional, Dict, Any

# Third-party imports.
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import wandb
import ot
from scipy.spatial.distance import cdist

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

# Local application imports.
from mirror.utils.schedule import general_interp
from mirror.utils.runtime import get_wandb_mode
from mirror.utils.config import save_yaml_config
from mirror.utils.tensor import to_numpy, to_tensor
from mirror.networks.utils import temp_freeze_network


class SymmetryTrainer:
    """Learn a latent MDP symmetry under a fixed group representation.

    Observation and action autoencoders map each transition
    ``(obs, action, obs_next)`` to latents. The first ``num_equiv * lie_dim``
    latent dimensions transform under the group representation of
    ``train_generator`` and the remaining dimensions are left unchanged. A
    discriminator compares real transitions with group-transformed ones, and
    the autoencoders are trained so that transformed transitions look real
    (adversarial loss) while satisfying the identity, invertibility (inverse)
    and compatibility (composition) losses and a non-triviality regularizer.
    The group representation has no trainable parameters and the
    raw-observation autoencoder is frozen.

    Call :meth:`train` to run the optimization.
    """

    def __init__(
        self,
        exp_name: str,
        observation_modes: list,
        obs_autoencoder: nn.Module,
        obs_raw_autoencoder: nn.Module,
        action_autoencoder: nn.Module,
        train_generator: nn.Module,
        eval_generator: nn.Module,
        discriminator: nn.Module,
        obs_normalizer: nn.Module,
        obs_raw_normalizer: nn.Module,
        action_normalizer: nn.Module,
        reward_normalizer: nn.Module,
        env: Any,
        vis_obs_raw_func: Optional[Any],
        vis_action_func: Optional[Any],
        train_dataset: Any,
        eval_dataset: Any,
        vis_dataset: Any,
        device: torch.device,
        num_equiv_obs: int,
        num_equiv_action: int,
        lie_dim: int,
        seed: int,
        adv_loss_type: str = "hinge",
        discriminator_steps: int = 1,
        num_steps: int = 1_000,
        lr_autoencoder: float = 1e-4,
        lr_generator: float = 1e-4,
        lr_discriminator: float = 1e-4,
        w_id: float = 1.0,
        w_comp: float = 1.0,
        w_inv: float = 1.0,
        w_reg: float = 0.1,
        w_adv: float = 1.0,
        w_lat: float = 1.0,
        batch_size: int = 128,
        adv_warmup_steps: int = 0,
        reg_warmup_steps: int = 0,
        wandb_config: Optional[Dict[str, Any]] = None,
        wandb_log_interval: int = 1,
        wandb_log_image_interval: int = 500,
        wandb_log_image_warmup: int = 5000,
        wandb_log_image_interval_max: int = 10000,
        save_interval: int = 2000,
        eval_interval: int = 500,
    ):
        """Initialize the trainer.

        Args:
            exp_name: Experiment config name. Names the W&B project and the
                checkpoint folder.
            observation_modes: Observation modes whose features form the
                latent observation.
            obs_autoencoder: Autoencoder for the observation features.
            obs_raw_autoencoder: Frozen raw-observation autoencoder from
                stage 1. Used to decode observations for visualization.
            action_autoencoder: Action autoencoder.
            train_generator: Group used in training. Random elements are
                sampled from it at every step.
            eval_generator: Finite group whose elements are enumerated for
                evaluation and visualization.
            discriminator: Discriminator over ``(obs, action, obs_next,
                reward)`` transitions.
            obs_normalizer: Normalizer for observation features.
            obs_raw_normalizer: Normalizers for raw observations.
            action_normalizer: Normalizer for actions.
            reward_normalizer: Normalizer for reward vectors.
            env: Environment instance. Stored but not used.
            vis_obs_raw_func: Function that turns raw observations into
                images, or ``None`` to skip visualization.
            vis_action_func: Function that turns actions into images, or
                ``None`` to skip visualization.
            train_dataset: Dataset of training transitions.
            eval_dataset: Dataset of evaluation transitions, used for the
                sliced Wasserstein distance.
            vis_dataset: Dataset with raw observations, used for
                visualization.
            device: Torch device used for tensors and modules.
            num_equiv_obs: Number of ``lie_dim``-dimensional equivariant blocks
                in the observation latent.
            num_equiv_action: Number of equivariant blocks in the action latent.
            lie_dim: Dimension of each equivariant block.
            seed: Random seed. Names the checkpoint folder and seeds the
                projections of the sliced Wasserstein distance.
            adv_loss_type: Adversarial loss type, for example ``"hinge"``.
            discriminator_steps: Discriminator updates per training step.
            num_steps: Number of training steps.
            lr_autoencoder: Learning rate of the observation and action autoencoders.
            lr_generator: Unused: the group representation has no trainable
                parameters. Accepted so that configs that set it still load.
            lr_discriminator: Learning rate of the discriminator.
            w_id: Weight of the identity loss (``L_id`` in the paper):
                reconstruction in input space and re-encoding consistency in
                latent space.
            w_comp: Weight of the compatibility (composition) loss
                (``L_comp``): applying ``g`` and then ``h`` must match
                applying their product.
            w_inv: Weight of the invertibility (inverse) loss (``L_inv``):
                applying ``g`` and then its inverse must recover the input.
            w_reg: Final weight of the regularizers: the non-triviality
                terms, which penalize similarity between an observation and
                its transform, and a term that keeps the action norm.
            w_adv: Final weight of the adversarial loss (``L_adv``).
            w_lat: Extra factor on the latent-space terms of the identity,
                inverse and composition losses.
            batch_size: Batch size for training and evaluation.
            adv_warmup_steps: Steps over which the adversarial weight
                ramps linearly from 0 to ``w_adv``.
            reg_warmup_steps: Steps over which the regularizer weight
                ramps (cosine schedule) from 0 to ``w_reg``.
            wandb_config: Run configuration. Logged to W&B and saved next to
                the checkpoints.
            wandb_log_interval: Log metrics every this many steps.
            wandb_log_image_interval: Initial visualization interval.
            wandb_log_image_warmup: Step after which the visualization
                interval doubles at each visualization.
            wandb_log_image_interval_max: Largest visualization interval.
            save_interval: Checkpoint interval in steps.
            eval_interval: Interval in steps of the sliced Wasserstein
                evaluation.
        """
        super().__init__()

        # Save components.
        self.exp_name = exp_name
        self.observation_modes = observation_modes
        self.obs_raw_autoencoder = obs_raw_autoencoder.to(device)
        self.obs_autoencoder = obs_autoencoder.to(device)
        self.action_autoencoder = action_autoencoder.to(device)
        self.train_generator = train_generator.to(device)
        self.eval_generator = eval_generator.to(device)
        self.discriminator = discriminator.to(device)
        self.obs_normalizer = obs_normalizer
        self.obs_raw_normalizer = obs_raw_normalizer
        self.action_normalizer = action_normalizer
        self.reward_normalizer = reward_normalizer
        self.env = env
        self.vis_obs_raw_func = vis_obs_raw_func
        self.vis_action_func = vis_action_func
        self.num_visualize = 6
        self.train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.eval_dataloader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=True)
        self.vis_dataloader = DataLoader(vis_dataset, batch_size=self.num_visualize, shuffle=True)
        self.train_data_iter = iter(self.train_dataloader)
        self.eval_data_iter = iter(self.eval_dataloader)
        self.vis_data_iter = iter(self.vis_dataloader)
        self.device = device

        # Assertions.
        assert self.obs_raw_autoencoder.use_spherical_latent, "obs_raw_autoencoder must use spherical latent for obs symmetry discovery"
        assert self.obs_autoencoder.spherical_input, "obs_autoencoder must use spherical input for obs symmetry discovery"

        # Training & structure params.
        self.num_equiv_obs = num_equiv_obs
        self.num_equiv_action = num_equiv_action
        self.lie_dim = lie_dim
        self.seed = seed

        # Hyper-parameters.
        self.adv_loss_type = adv_loss_type
        self.discriminator_steps = discriminator_steps
        self.num_steps = num_steps
        self.lr_autoencoder = lr_autoencoder
        self.lr_generator = lr_generator
        self.lr_discriminator = lr_discriminator
        self.w_id = w_id
        self.w_comp = w_comp
        self.w_inv = w_inv
        self.w_reg = w_reg
        self.w_adv = w_adv
        self.w_lat = w_lat
        self.batch_size = batch_size
        self.adv_warmup_steps = adv_warmup_steps
        self.reg_warmup_steps = reg_warmup_steps
        self.wandb_config = wandb_config or {}
        self.wandb_log_interval = wandb_log_interval
        self.wandb_log_image_interval = wandb_log_image_interval
        self.wandb_log_image_warmup = wandb_log_image_warmup
        self.wandb_log_image_interval_max = wandb_log_image_interval_max
        self.save_interval = save_interval
        self.eval_interval = eval_interval

        # Optimizers.
        self.opt_obs_autoencoder = Adam([
            {"params": self.obs_autoencoder.encoder.parameters(), "lr": lr_autoencoder, "betas": (0.5, 0.999)},
            {"params": self.obs_autoencoder.decoder.parameters(), "lr": lr_autoencoder, "betas": (0.5, 0.999)},
        ])
        self.opt_action_autoencoder = Adam([
            {"params": self.action_autoencoder.encoder.parameters(), "lr": lr_autoencoder, "betas": (0.5, 0.999)},
            {"params": self.action_autoencoder.decoder.parameters(), "lr": lr_autoencoder, "betas": (0.5, 0.999)},
        ])
        self.opt_discriminator = Adam(self.discriminator.parameters(), lr=lr_discriminator, betas=(0.5, 0.999))

        # Book-keeping state.
        self._wandb_active = False
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if self.seed is not None:
            self._run_name = f"run_seed{self.seed}_{timestamp}"
        else:
            self._run_name = f"run_{timestamp}"
        self._config_saved = False

        # Buffer.
        self._obs_scale = None
        self._action_scale = None
        self._reward_scale = None

    def get_train_batch(self):
        """Return the next training batch on the device, restarting the loader if needed."""
        try:
            outs = next(self.train_data_iter)
        except StopIteration:
            # Reset the iterator when an epoch ends.
            self.train_data_iter = iter(self.train_dataloader)
            outs = next(self.train_data_iter)

        return to_tensor(outs, device=self.device, dtype=torch.float32)

    def get_eval_batch(self):
        """Return the next evaluation batch on the device, restarting the loader if needed."""
        try:
            outs = next(self.eval_data_iter)
        except StopIteration:
            # Reset the iterator when an epoch ends.
            self.eval_data_iter = iter(self.eval_dataloader)
            outs = next(self.eval_data_iter)

        return to_tensor(outs, device=self.device, dtype=torch.float32)

    def get_vis_batch(self):
        """Return the next visualization batch on the device, restarting the loader if needed."""
        try:
            outs = next(self.vis_data_iter)
        except StopIteration:
            # Reset the iterator when an epoch ends.
            self.vis_data_iter = iter(self.vis_dataloader)
            outs = next(self.vis_data_iter)

        return to_tensor(outs, device=self.device, dtype=torch.float32)

    def encode_to_latent(self, data):
        """Encode a batch of transitions.

        Args:
            data: Mapping with ``obs``, ``action`` and ``obs_next`` tensors.

        Returns:
            Mapping with the latents ``z_obs``, ``z_action`` and ``z_obs_next``.
        """
        obs = data["obs"]
        action = data["action"]
        obs_next = data["obs_next"]

        # Encode obs, a, obs_next to latent space.
        z_obs, _ = self.obs_autoencoder.encode(obs)
        z_action, _ = self.action_autoencoder.encode(action)
        z_obs_next, _ = self.obs_autoencoder.encode(obs_next)

        return {
            "z_obs": z_obs,
            "z_action": z_action,
            "z_obs_next": z_obs_next
        }

    def decode_from_latent(self, latent_data):
        """Decode latent transitions.

        Args:
            latent_data: Mapping with ``z_obs``, ``z_action`` and ``z_obs_next``.

        Returns:
            Mapping with the decoded ``obs``, ``action`` and ``obs_next``.
        """
        z_obs = latent_data["z_obs"]
        z_action = latent_data["z_action"]
        z_obs_next = latent_data["z_obs_next"]

        # Decode the transformed latent.
        g_obs = self.obs_autoencoder.decode(z_obs)
        g_action = self.action_autoencoder.decode(z_action)
        g_obs_next = self.obs_autoencoder.decode(z_obs_next)

        return {
            "obs": g_obs,
            "action": g_action,
            "obs_next": g_obs_next,
        }

    def latent_group_transform(self, latent_data, g_matrices):
        """Apply group elements to latent transitions.

        The equivariant part of each latent (the first ``num_equiv * lie_dim``
        dimensions, viewed as ``num_equiv`` blocks of size ``lie_dim``) is
        transformed by ``train_generator``; the invariant part is kept.

        Args:
            latent_data: Mapping with ``z_obs``, ``z_action`` and ``z_obs_next``.
            g_matrices: Batch of group representation matrices.

        Returns:
            Mapping with the transformed ``z_obs``, ``z_action`` and
            ``z_obs_next``.
        """
        z_obs = latent_data["z_obs"]
        z_action = latent_data["z_action"]
        z_obs_next = latent_data["z_obs_next"]

        # Split the latent into equivariant and invariant parts.
        idx_obs = self.num_equiv_obs * self.lie_dim
        idx_action = self.num_equiv_action * self.lie_dim
        z_obs_equiv, z_obs_invar = z_obs[:, :idx_obs], z_obs[:, idx_obs:]
        z_action_equiv, z_action_invar = z_action[:, :idx_action], z_action[:, idx_action:]
        z_obs_next_equiv, z_obs_next_invar = z_obs_next[:, :idx_obs], z_obs_next[:, idx_obs:]

        # Generate transformed latent obs and action.
        batch_size = z_action.shape[0]
        z_equiv = torch.cat([
            z_obs_equiv.reshape(batch_size, self.num_equiv_obs, self.lie_dim),
            z_action_equiv.reshape(batch_size, self.num_equiv_action, self.lie_dim),
            z_obs_next_equiv.reshape(batch_size, self.num_equiv_obs, self.lie_dim),
            ], dim=1)

        # Transform the equivariant latent with generator.
        if z_equiv.numel() > 0:
            g_z_equiv = self.train_generator(z_equiv, g_matrices)
            idx_s = self.num_equiv_obs
            idx_action = idx_s + self.num_equiv_action
            idx_obs_next = idx_action + self.num_equiv_obs
            g_z_obs_equiv = g_z_equiv[:, 0:idx_s].reshape(z_obs_equiv.shape)
            g_z_action_equiv = g_z_equiv[:, idx_s:idx_action].reshape(z_action_equiv.shape)
            g_z_obs_next_equiv = g_z_equiv[:, idx_action:idx_obs_next].reshape(z_obs_next_equiv.shape)

            # Concat the transformed equivariant latent with invariant latent.
            g_z_obs = torch.cat([g_z_obs_equiv, z_obs_invar], dim=-1)
            g_z_action = torch.cat([g_z_action_equiv, z_action_invar], dim=-1)
            g_z_obs_next = torch.cat([g_z_obs_next_equiv, z_obs_next_invar], dim=-1)

        else:
            g_z_obs = z_obs_invar
            g_z_action = z_action_invar
            g_z_obs_next = z_obs_next_invar

        return {
            "z_obs": g_z_obs,
            "z_action": g_z_action,
            "z_obs_next": g_z_obs_next
        }

    def group_transform(self, data, g_matrices):
        """Encode transitions, apply group elements in latent space, and decode.

        Args:
            data: Mapping with ``obs``, ``action`` and ``obs_next`` tensors.
            g_matrices: Batch of group representation matrices.

        Returns:
            Mapping with the transformed ``obs``, ``action`` and ``obs_next``.
        """
        z_data = self.encode_to_latent(data)
        g_z_data = self.latent_group_transform(z_data, g_matrices)
        g_data = self.decode_from_latent(g_z_data)
        return g_data

    def _get_scheduled_param(self, step, name):
        """Return a scheduled loss weight for the current step.

        Args:
            step: Current training step.
            name: ``"gan"`` for the adversarial weight or ``"reg"`` for the
                regularizer weight.

        Returns:
            Scheduled weight.

        Raises:
            ValueError: If ``name`` is not a supported schedule.
        """
        if name == "gan":
            return general_interp(
                x=step,
                xp=[0, self.adv_warmup_steps],
                fp=[0, self.w_adv],
                methods=["linear"]
            )
        elif name == "reg":
            return general_interp(
                x=step,
                xp=[0, self.reg_warmup_steps],
                fp=[0, self.w_reg],
                methods=["cosine"]
            )
        else:
            raise ValueError(f"{name} is not supported")

    def _train_discriminator(self, step):
        """Run one discriminator update on real versus group-transformed transitions.

        Args:
            step: Current training step.

        Returns:
            Dictionary of discriminator metrics.
        """
        # Set training mode.
        self.obs_raw_autoencoder.eval()
        self.obs_autoencoder.train()
        self.action_autoencoder.train()
        self.train_generator.train()
        self.discriminator.train()

        wandb_log = {}

        # Sample real data.
        real_data = self.get_train_batch()
        reward = real_data["reward"]

        # Sample g matrices.
        action = real_data["action"]
        g_matrices = self.train_generator.sample_g_matrices(
            batch_size=action.shape[0], device=action.device, dtype=action.dtype
        )

        # Transform the real data with g.
        g_data = self.group_transform(real_data, g_matrices)

        # Compute discriminator loss.
        d_real = self.discriminator(
            obs=real_data["obs"],
            action=real_data["action"],
            obs_next=real_data["obs_next"],
            reward=reward,
        )
        d_fake = self.discriminator(
            obs=g_data["obs"],
            action=g_data["action"],
            obs_next=g_data["obs_next"],
            reward=reward,
        )

        loss = 0.0
        for key in d_real:
            d_item_real = d_real[key]
            d_item_fake = d_fake[key]
            d_item_loss = self.discriminator.discriminator_loss(d_real=d_item_real, d_fake=d_item_fake, loss_type=self.adv_loss_type)
            wandb_log[f"GAN Discriminator/{key.capitalize()} Loss"] = d_item_loss.item()
            wandb_log[f"GAN Discriminator/{key.capitalize()} Real Score"] = d_item_real.mean().item()
            wandb_log[f"GAN Discriminator/{key.capitalize()} Fake Score"] = d_item_fake.mean().item()
            loss += d_item_loss
        wandb_log["GAN Discriminator/Total Loss"] = loss.item()

        # Weight update.
        self.opt_discriminator.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=1.0)
        self.opt_discriminator.step()

        return wandb_log

    def _train_generator(self, step):
        """Run one update of the observation and action autoencoders.

        The loss combines the identity, non-triviality, inverse, composition
        and adversarial terms. The discriminator is frozen by the caller.

        Args:
            step: Current training step.

        Returns:
            Dictionary of loss terms and statistics.
        """
        # Set training mode.
        self.obs_raw_autoencoder.eval()
        self.obs_autoencoder.train()
        self.action_autoencoder.train()
        self.train_generator.train()
        self.discriminator.train()

        wandb_log = {}

        # Sample real data.
        data = self.get_train_batch()
        batch_size = data["action"].shape[0]
        device = data["action"].device
        dtype = data["action"].dtype

        # Sample g matrices.
        g_matrices = self.train_generator.sample_g_matrices(batch_size=batch_size, device=device, dtype=dtype)
        g_inv_matrices = self.train_generator.get_g_inverse(g_matrices)

        # Sample h matrices for composition loss.
        h_matrices = self.train_generator.sample_g_matrices(batch_size=batch_size, device=device, dtype=dtype)
        hg_matrices = torch.bmm(g_matrices, h_matrices)

        # Encode data to latent space.
        z_data = self.encode_to_latent(data)

        # Transform real data with identity.
        e_data = self.decode_from_latent(z_data)

        # Transform the real data with g.
        g_z_data = self.latent_group_transform(z_data, g_matrices)
        g_data = self.decode_from_latent(g_z_data)

        # Re-encode the real data.
        r_z_data = self.encode_to_latent(e_data)

        # Transform the g_data with g inverse.
        r_g_z_data = self.encode_to_latent(g_data)
        g_inv_g_z_data = self.latent_group_transform(r_g_z_data, g_inv_matrices)
        g_inv_g_data = self.decode_from_latent(g_inv_g_z_data)

        # Transform the g_data with h.
        h_g_z_data = self.latent_group_transform(r_g_z_data, h_matrices)
        h_g_data = self.decode_from_latent(h_g_z_data)

        # Transform the real data with hg.
        hg_z_data = self.latent_group_transform(z_data, hg_matrices)
        hg_data = self.decode_from_latent(hg_z_data)

        # Compute Losses.
        loss = 0.0

        # Get identity loss.
        loss_e_action = self.action_autoencoder.get_recon_loss(x=data["action"], x_recon=e_data["action"])
        loss_e_obs = self.obs_autoencoder.get_recon_loss(x=data["obs"], x_recon=e_data["obs"])
        loss_e_obs_next = self.obs_autoencoder.get_recon_loss(x=data["obs_next"], x_recon=e_data["obs_next"])
        loss += self.w_id * loss_e_action
        loss += self.w_id * loss_e_obs
        loss += self.w_id * loss_e_obs_next
        wandb_log["Observation/VAE Reconstruction Loss"] = loss_e_obs.item()
        wandb_log["Action/VAE Reconstruction Loss"] = loss_e_action.item()
        wandb_log["Observation Next/VAE Reconstruction Loss"] = loss_e_obs_next.item()

        # Get latent identity loss.
        loss_e_z_action = F.mse_loss(z_data["z_action"], r_z_data["z_action"])
        loss_e_z_obs = F.mse_loss(z_data["z_obs"], r_z_data["z_obs"])
        loss_e_z_obs_next = F.mse_loss(z_data["z_obs_next"], r_z_data["z_obs_next"])
        loss += self.w_lat * self.w_id * loss_e_z_action
        loss += self.w_lat * self.w_id * loss_e_z_obs
        loss += self.w_lat * self.w_id * loss_e_z_obs_next
        wandb_log["Observation/Latent VAE Reconstruction Loss"] = loss_e_z_obs.item()
        wandb_log["Action/Latent VAE Reconstruction Loss"] = loss_e_z_action.item()
        wandb_log["Observation Next/Latent VAE Reconstruction Loss"] = loss_e_z_obs_next.item()

        # Input Space Similarity (Log only)
        similarity_obs = self._cosine_similarity(g_data["obs"], data["obs"]).item()
        similarity_action = self._cosine_similarity(g_data["action"], data["action"]).item()
        similarity_obs_next = self._cosine_similarity(g_data["obs_next"], data["obs_next"]).item()
        wandb_log["Observation Similarity/Cosine Similarity"] = similarity_obs
        wandb_log["Action Similarity/Cosine Similarity"] = similarity_action
        wandb_log["Observation Next Similarity/Cosine Similarity"] = similarity_obs_next

        # Latent Space Similarity (Log only)
        similarity_z_obs = self._cosine_similarity(g_z_data["z_obs"], z_data["z_obs"]).item()
        similarity_z_action = self._cosine_similarity(g_z_data["z_action"], z_data["z_action"]).item()
        similarity_z_obs_next = self._cosine_similarity(g_z_data["z_obs_next"], z_data["z_obs_next"]).item()
        wandb_log["Observation Similarity/Latent Cosine Similarity"] = similarity_z_obs
        wandb_log["Action Similarity/Latent Cosine Similarity"] = similarity_z_action
        wandb_log["Observation Next Similarity/Latent Cosine Similarity"] = similarity_z_obs_next

        # Latent Observation Similarity Regularization.
        w_reg = self._get_scheduled_param(step, "reg")
        loss_z_obs_reg = self._latent_reg_loss(z_x=z_data["z_obs"], g_z_x=g_z_data["z_obs"])
        loss_z_obs_next_reg = self._latent_reg_loss(z_x=z_data["z_obs_next"], g_z_x=g_z_data["z_obs_next"])
        loss += w_reg * loss_z_obs_reg
        loss += w_reg * loss_z_obs_next_reg
        wandb_log["Observation/Latent Similarity Loss"] = loss_z_obs_reg.item()
        wandb_log["Observation Next/Latent Similarity Loss"] = loss_z_obs_next_reg.item()

        # Observation Similarity Regularization.
        loss_obs_reg = self._reg_loss(x=data["obs"], g_x=g_data["obs"], z_x=z_data["z_obs"], g_z_x=g_z_data["z_obs"])
        loss_obs_next_reg = self._reg_loss(x=data["obs_next"], g_x=g_data["obs_next"], z_x=z_data["z_obs_next"], g_z_x=g_z_data["z_obs_next"])
        loss += w_reg * loss_obs_reg
        loss += w_reg * loss_obs_next_reg
        wandb_log["Observation/Similarity Loss"] = loss_obs_reg.item()
        wandb_log["Observation Next/Similarity Loss"] = loss_obs_next_reg.item()

        # Action Norm Regularization.
        action_norm = torch.norm(data["action"], dim=-1)
        g_action_norm = torch.norm(g_data["action"], dim=-1)
        loss_action_norm = F.mse_loss(g_action_norm, action_norm.detach())
        loss += w_reg * loss_action_norm
        wandb_log["Action/Norm Regularization Loss"] = loss_action_norm.item()

        # Group Inverse Consistency Loss in Input Space.
        loss_eq_obs = self.obs_autoencoder.get_recon_loss(x=data["obs"], x_recon=g_inv_g_data["obs"])
        loss_eq_action = self.action_autoencoder.get_recon_loss(x=data["action"], x_recon=g_inv_g_data["action"])
        loss_eq_obs_next = self.obs_autoencoder.get_recon_loss(x=data["obs_next"], x_recon=g_inv_g_data["obs_next"])
        loss += self.w_inv * loss_eq_obs
        loss += self.w_inv * loss_eq_action
        loss += self.w_inv * loss_eq_obs_next
        wandb_log["Observation/Inverse Consistency Loss"] = loss_eq_obs.item()
        wandb_log["Action/Inverse Consistency Loss"] = loss_eq_action.item()
        wandb_log["Observation Next/Inverse Consistency Loss"] = loss_eq_obs_next.item()

        # Group Inverse Consistency Loss in Latent Space.
        loss_eq_z_obs = F.mse_loss(z_data["z_obs"], g_inv_g_z_data["z_obs"])
        loss_eq_z_action = F.mse_loss(z_data["z_action"], g_inv_g_z_data["z_action"])
        loss_eq_z_obs_next = F.mse_loss(z_data["z_obs_next"], g_inv_g_z_data["z_obs_next"])
        loss += self.w_lat * self.w_inv * loss_eq_z_obs
        loss += self.w_lat * self.w_inv * loss_eq_z_action
        loss += self.w_lat * self.w_inv * loss_eq_z_obs_next
        wandb_log["Observation/Latent Inverse Consistency Loss"] = loss_eq_z_obs.item()
        wandb_log["Action/Latent Inverse Consistency Loss"] = loss_eq_z_action.item()
        wandb_log["Observation Next/Latent Inverse Consistency Loss"] = loss_eq_z_obs_next.item()

        # Group Composition Loss in Input Space.
        loss_comp_obs = self.obs_autoencoder.get_recon_loss(x=h_g_data["obs"], x_recon=hg_data["obs"])
        loss_comp_action = self.action_autoencoder.get_recon_loss(x=h_g_data["action"], x_recon=hg_data["action"])
        loss_comp_obs_next = self.obs_autoencoder.get_recon_loss(x=h_g_data["obs_next"], x_recon=hg_data["obs_next"])
        loss += self.w_comp * loss_comp_obs
        loss += self.w_comp * loss_comp_action
        loss += self.w_comp * loss_comp_obs_next
        wandb_log["Observation/Composition Loss"] = loss_comp_obs.item()
        wandb_log["Action/Composition Loss"] = loss_comp_action.item()
        wandb_log["Observation Next/Composition Loss"] = loss_comp_obs_next.item()

        # Group Latent Composition Loss.
        loss_comp_z_obs = F.mse_loss(h_g_z_data["z_obs"], hg_z_data["z_obs"])
        loss_comp_z_action = F.mse_loss(h_g_z_data["z_action"], hg_z_data["z_action"])
        loss_comp_z_obs_next = F.mse_loss(h_g_z_data["z_obs_next"], hg_z_data["z_obs_next"])
        loss += self.w_lat * self.w_comp * loss_comp_z_obs
        loss += self.w_lat * self.w_comp * loss_comp_z_action
        loss += self.w_lat * self.w_comp * loss_comp_z_obs_next
        wandb_log["Observation/Latent Composition Loss"] = loss_comp_z_obs.item()
        wandb_log["Action/Latent Composition Loss"] = loss_comp_z_action.item()
        wandb_log["Observation Next/Latent Composition Loss"] = loss_comp_z_obs_next.item()

        # GAN Generator loss.
        generator_loss = 0.0
        d_g_fake = self.discriminator(
            obs=g_data["obs"],
            action=g_data["action"],
            obs_next=g_data["obs_next"],
            reward=data["reward"],
        )
        for key in d_g_fake:
            d_item_fake = d_g_fake[key]
            d_item_loss = self.discriminator.generator_loss(d_fake=d_item_fake, loss_type=self.adv_loss_type)
            generator_loss += d_item_loss
            wandb_log[f"GAN Generator/{key.capitalize()} Score"] = d_item_fake.mean().item()

        w_adv = self._get_scheduled_param(step, "gan")
        loss += w_adv * generator_loss
        wandb_log["GAN Generator/Total Loss"] = generator_loss.item()

        # Stats Logging.
        # Normalized stats.
        wandb_log["Status/Observation Mean"] = self.obs_autoencoder.running_x_mean.mean().item()
        wandb_log["Status/Observation Std"] = self.obs_autoencoder.running_x_std.mean().item()
        wandb_log["Status/Action Mean"] = self.action_autoencoder.running_x_mean.mean().item()
        wandb_log["Status/Action Std"] = self.action_autoencoder.running_x_std.mean().item()

        # Latent stats.
        wandb_log["Status/Observation Mu Mean"] = self.obs_autoencoder.running_mu_mean.mean().item()
        wandb_log["Status/Observation Mu Std"] = self.obs_autoencoder.running_mu_std.mean().item()
        wandb_log["Status/Action Mu Mean"] = self.action_autoencoder.running_mu_mean.mean().item()
        wandb_log["Status/Action Mu Std"] = self.action_autoencoder.running_mu_std.mean().item()

        # Weight Update.
        self.opt_obs_autoencoder.zero_grad()
        self.opt_action_autoencoder.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.obs_autoencoder.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.action_autoencoder.parameters(), max_norm=1.0)
        self.opt_obs_autoencoder.step()
        self.opt_action_autoencoder.step()

        return wandb_log

    def train(self):
        """Run the training loop with evaluation, visualization, and checkpoints."""
        for step in tqdm(range(self.num_steps + 1), smoothing=0.0):
            wandb_log = {}

            # Train the discriminator.
            discriminator_steps = self.discriminator_steps
            wandb_log["GAN Discriminator/num_updates"] = discriminator_steps

            for _ in range(discriminator_steps):
                log = self._train_discriminator(step)
            wandb_log.update(log)

            # Train the generator.
            with temp_freeze_network(self.discriminator):
                log = self._train_generator(step)
                wandb_log.update(log)

            # Evaluation.
            if step % self.eval_interval == 0:
                print(f"Evaluation at iter {step}")

                # Evaluate with distance metrics between real and transformed data.
                group_order = self.eval_generator.order
                for i in range(group_order):
                    log = self.eval_distances(idx=i, metrics=["wasserstein"])
                    wandb_log.update(log)

            # Visualization.
            if step % self.wandb_log_image_interval == 0:
                # Visualize the evaluation results if possible.
                if self.vis_obs_raw_func is not None and self.vis_action_func is not None:
                    print(f"Visualization at iter {step}")
                    log = self.eval_visualize(num_samples=self.num_visualize)
                    wandb_log.update(log)

                    # Adjust wandb image log interval.
                    if step > self.wandb_log_image_warmup:
                        self.wandb_log_image_interval = int(min(
                            self.wandb_log_image_interval_max,
                            int(self.wandb_log_image_interval * 2)
                        ))

            # Save checkpoint.
            if step % self.save_interval == 0:
                self._save_checkpoint(step)

            # Log to wandb.
            self._log_to_wandb(step, wandb_log)

    def visualize_as_grid(
        self,
        vis_obs_raw,
        vis_action,
        vis_obs_raw_next,
        vis_g_obs_raw,
        vis_g_action,
        vis_g_obs_raw_next,
        vis_g_inv_g_obs_raw,
        vis_g_inv_g_action,
        vis_g_inv_g_obs_raw_next,
    ):
        """Render one transition, its transform and its round trip as a 3x3 grid.

        Rows show the original transition, its transform ``g x`` and the
        round trip ``g^-1 g x``; columns show observation, action and next
        observation. Every argument is an image array.

        Returns:
            RGB image of the grid as a ``uint8`` array.
        """
        fig = Figure(figsize=(4, 4))
        canvas = FigureCanvas(fig)
        axs = fig.subplots(3, 3)

        for ax in axs.flatten():
            ax.axis("off")

        # Original data.
        axs[0, 0].set_title("Obs")
        axs[0, 0].imshow(vis_obs_raw)

        axs[0, 1].set_title("Action")
        axs[0, 1].imshow(vis_action)

        axs[0, 2].set_title("Obs Next")
        axs[0, 2].imshow(vis_obs_raw_next)

        # Transformed data.
        axs[1, 0].set_title("Trans Obs")
        axs[1, 0].imshow(vis_g_obs_raw)

        axs[1, 1].set_title("Trans Action")
        axs[1, 1].imshow(vis_g_action)

        axs[1, 2].set_title("Trans Obs Next")
        axs[1, 2].imshow(vis_g_obs_raw_next)

        # Inverse Transformed data.
        axs[2, 0].set_title("Inv Trans Obs")
        axs[2, 0].imshow(vis_g_inv_g_obs_raw)

        axs[2, 1].set_title("Inv Trans Action")
        axs[2, 1].imshow(vis_g_inv_g_action)

        axs[2, 2].set_title("Inv Trans Obs Next")
        axs[2, 2].imshow(vis_g_inv_g_obs_raw_next)

        fig.tight_layout()
        canvas.draw()

        # Get width/height of the rendered figure.
        w, h = fig.canvas.get_width_height()

        # Read the rendered RGBA buffer and drop the alpha channel.
        buf = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8)
        buf = buf.reshape((h, w, 4))
        image = buf[..., :3].copy()

        fig.clear()
        return image

    def _median_pairwise_scale(self, x, eps=1e-12, max_n=2000, seed=0):
        """Return the median pairwise Euclidean distance of the rows of ``x``.

        At most ``max_n`` rows, drawn with a fixed ``seed``, are used.
        """
        x = np.asarray(x)
        n = x.shape[0]
        if n > max_n:
            rng = np.random.default_rng(seed)
            idx = rng.choice(n, size=max_n, replace=False)
            x_subset = x[idx]
        else:
            x_subset = x

        distances = cdist(x_subset, x_subset, metric="euclidean")
        iu = np.triu_indices(distances.shape[0], 1)
        s = np.median(distances[iu])
        return float(s + eps)

    @torch.no_grad()
    def eval_distances(self, idx, metrics=["wasserstein"]):
        """Compare the evaluation set with its transform by one group element.

        Transitions ``(obs, action, obs_next, reward)`` are mean-centered,
        divided by their median pairwise distance, and compared with the
        sliced Wasserstein distance.

        Args:
            idx: Index of the element of ``eval_generator``.
            metrics: Metrics to compute; only ``"wasserstein"`` is supported.

        Returns:
            Dictionary of metrics ready for logging.
        """
        # Set evaluation mode.
        self.obs_autoencoder.eval()
        self.action_autoencoder.eval()
        self.train_generator.eval()
        self.discriminator.eval()
        wandb_log = {}

        # Sample real data.
        real_obs = []
        real_action = []
        real_reward = []
        real_obs_next = []

        fake_obs = []
        fake_action = []
        fake_obs_next = []
        fake_reward = []

        for batch_data in self.eval_dataloader:
            # Create data from the real distribution.
            data = to_tensor(batch_data, device=self.device, dtype=torch.float32)
            batch_size = data["action"].shape[0]

            # Normalized data, subtracting only the mean.
            obs_norm = self.obs_normalizer.normalize(data["obs"], method="mean")
            action_norm = self.action_normalizer.normalize(data["action"], method="mean")
            r_norm = self.reward_normalizer.normalize(data["reward"].view(batch_size, -1), method="mean")
            obs_next_norm = self.obs_normalizer.normalize(data["obs_next"], method="mean")

            # Get real data.
            real_obs.append(obs_norm)
            real_action.append(action_norm)
            real_obs_next.append(obs_next_norm)
            real_reward.append(r_norm)

            # Sample g transformation.
            batch_size = data["action"].shape[0]
            device = data["action"].device
            dtype = data["action"].dtype
            g_matrices = self.eval_generator.get_g_matrices(
                batch_size=batch_size, idx=idx, device=device, dtype=dtype
            )

            # Transform the real data with g.
            g_data = self.group_transform(data, g_matrices)

            # Normalized data, subtracting only the mean.
            g_obs_norm = self.obs_normalizer.normalize(g_data["obs"], method="mean")
            g_action_norm = self.action_normalizer.normalize(g_data["action"], method="mean")
            g_obs_next_norm = self.obs_normalizer.normalize(g_data["obs_next"], method="mean")
            r_norm = self.reward_normalizer.normalize(data["reward"].view(batch_size, -1), method="mean")

            # Get the transformed data.
            fake_obs.append(g_obs_norm)
            fake_action.append(g_action_norm)
            fake_obs_next.append(g_obs_next_norm)
            fake_reward.append(r_norm)

        real_obs = torch.cat(real_obs, dim=0)
        real_action = torch.cat(real_action, dim=0)
        real_obs_next = torch.cat(real_obs_next, dim=0)
        real_reward = torch.cat(real_reward, dim=0)

        fake_obs = torch.cat(fake_obs, dim=0)
        fake_action = torch.cat(fake_action, dim=0)
        fake_obs_next = torch.cat(fake_obs_next, dim=0)
        fake_reward = torch.cat(fake_reward, dim=0)

        # Convert to numpy.
        real_obs = to_numpy(real_obs)
        real_action = to_numpy(real_action)
        real_obs_next = to_numpy(real_obs_next)
        real_reward = to_numpy(real_reward)

        fake_obs = to_numpy(fake_obs)
        fake_action = to_numpy(fake_action)
        fake_obs_next = to_numpy(fake_obs_next)
        fake_reward = to_numpy(fake_reward)

        # Compute the c distance.
        if self._obs_scale is None:
            self._obs_scale = self._median_pairwise_scale(real_obs)
        if self._action_scale is None:
            self._action_scale = self._median_pairwise_scale(real_action)
        if self._reward_scale is None:
            self._reward_scale = self._median_pairwise_scale(real_reward)

        # Apply the scales.
        real_obs = real_obs / self._obs_scale
        real_action = real_action / self._action_scale
        real_reward = real_reward / self._reward_scale
        real_obs_next = real_obs_next / self._obs_scale

        fake_obs = fake_obs / self._obs_scale
        fake_action = fake_action / self._action_scale
        fake_reward = fake_reward / self._reward_scale
        fake_obs_next = fake_obs_next / self._obs_scale

        # Concatenate data.
        xs = np.concatenate([real_obs, real_action, real_obs_next, real_reward], axis=1)
        xt = np.concatenate([fake_obs, fake_action, fake_obs_next, fake_reward], axis=1)

        # Compute evaluation distance.
        if "wasserstein" in metrics:
            key = self.eval_generator.get_idx_name(idx)
            print(f"Computing wasserstein distance at {key}...")
            # Seeded projections make the metric reproducible across runs.
            swd = ot.sliced_wasserstein_distance(xs, xt, n_projections=128, seed=self.seed)
            wandb_log[f"Eval Wasserstein Distance/{key}"] = swd
        return wandb_log

    @torch.no_grad()
    def eval_visualize(self, num_samples):
        """Render the action of every element of ``eval_generator`` as GIFs.

        Args:
            num_samples: Number of transitions to visualize.

        Returns:
            Dictionary of ``wandb.Video`` objects, one per sample.
        """
        # Set evaluation mode.
        self.obs_autoencoder.eval()
        self.action_autoencoder.eval()
        self.train_generator.eval()
        self.discriminator.eval()
        wandb_log = {}

        # Sample real data until we have enough samples.
        data = self.get_vis_batch()
        batch_size = data["action"].shape[0]
        dtype = data["action"].dtype
        device = data["action"].device

        # Convert to numpy.
        obs_raw_np = to_numpy(data["obs_raw"])
        action_np = to_numpy(data["action"])
        obs_raw_next_np = to_numpy(data["obs_raw_next"])

        # Sample generate n.
        group_order = self.eval_generator.order

        images = [[] for _ in range(num_samples)]
        for idx in range(group_order):

            # Sample g transformation matrices.
            g_matrices = self.eval_generator.get_g_matrices(
                batch_size=batch_size, idx=idx, device=device, dtype=dtype
            )

            # Get the inverse G matrices.
            g_inv_matrices = self.eval_generator.get_g_inverse(g_matrices)

            # Encode to latent and decode to raw observation.
            g_data = self.group_transform(data, g_matrices)
            g_obs_raw = self.obs_raw_autoencoder.decode(g_data["obs"])
            g_obs_raw_next = self.obs_raw_autoencoder.decode(g_data["obs_next"])

            # Apply inverse transformation.
            g_inv_g_data = self.group_transform(g_data, g_inv_matrices)
            g_inv_g_obs_raw = self.obs_raw_autoencoder.decode(g_inv_g_data["obs"])
            g_inv_g_obs_raw_next = self.obs_raw_autoencoder.decode(g_inv_g_data["obs_next"])

            # Convert to numpy.
            g_obs_raw_np = to_numpy(g_obs_raw)
            g_action_np = to_numpy(g_data["action"])
            g_obs_raw_next_np = to_numpy(g_obs_raw_next)

            g_inv_g_obs_raw_np = to_numpy(g_inv_g_obs_raw)
            g_inv_g_data_action_np = to_numpy(g_inv_g_data["action"])
            g_inv_g_obs_raw_next_np = to_numpy(g_inv_g_obs_raw_next)

            # Visualize the raw observations.
            vis_obs_dict = self.vis_obs_raw_func(obs_raw_np)
            vis_obs_next_dict = self.vis_obs_raw_func(obs_raw_next_np)
            vis_g_obs_dict = self.vis_obs_raw_func(g_obs_raw_np)
            vis_g_obs_next_dict = self.vis_obs_raw_func(g_obs_raw_next_np)
            vis_g_inv_g_obs_dict = self.vis_obs_raw_func(g_inv_g_obs_raw_np)
            vis_g_inv_g_obs_next_dict = self.vis_obs_raw_func(g_inv_g_obs_raw_next_np)

            # Visualize the actions.
            vis_action = self.vis_action_func(action_np)
            vis_g_action = self.vis_action_func(g_action_np)
            vis_g_inv_g_action = self.vis_action_func(g_inv_g_data_action_np)

            def merge_vis(vis_obs_dict, i):
                """Concatenate the images of sample ``i`` across observation modes."""
                vis_obs_list = list(vis_obs_dict[key][i] for key in vis_obs_dict)
                return cv2.hconcat(vis_obs_list)

            for i in range(num_samples):
                vis_obs = merge_vis(vis_obs_dict, i)
                vis_obs_next = merge_vis(vis_obs_next_dict, i)
                vis_g_obs = merge_vis(vis_g_obs_dict, i)
                vis_g_obs_next = merge_vis(vis_g_obs_next_dict, i)
                vis_g_inv_g_obs = merge_vis(vis_g_inv_g_obs_dict, i)
                vis_g_inv_g_obs_next = merge_vis(vis_g_inv_g_obs_next_dict, i)

                vis = self.visualize_as_grid(
                    vis_obs_raw=vis_obs,
                    vis_action=vis_action[i],
                    vis_obs_raw_next=vis_obs_next,
                    vis_g_obs_raw=vis_g_obs,
                    vis_g_action=vis_g_action[i],
                    vis_g_obs_raw_next=vis_g_obs_next,
                    vis_g_inv_g_obs_raw=vis_g_inv_g_obs,
                    vis_g_inv_g_action=vis_g_inv_g_action[i],
                    vis_g_inv_g_obs_raw_next=vis_g_inv_g_obs_next,
                )
                images[i].append(to_numpy(vis))
            plt.close('all')

        # Convert images to mp4 and upload to wandb.
        plt.close('all')
        for i in range(num_samples):
            frames = np.array(images[i])
            frames = np.transpose(frames, (0, 3, 1, 2)).copy()
            wandb_log[f"Eval Visualize/sample {i}"] = wandb.Video(frames, fps=4, format="gif")

        return wandb_log

    @staticmethod
    def _latent_reg_loss(z_x: torch.Tensor, g_z_x: torch.Tensor) -> torch.Tensor:
        """Non-triviality penalty in latent space.

        Returns the absolute value of the mean cosine similarity between the
        latents ``z_x`` and their transforms ``g_z_x``, which pushes the group
        action away from the identity.
        """
        cos_sim = F.cosine_similarity(z_x, g_z_x, dim=-1).mean()
        return F.l1_loss(cos_sim, torch.zeros_like(cos_sim))


    @staticmethod
    def _reg_loss(x, g_x, z_x, g_z_x) -> torch.Tensor:
        """Non-triviality penalty in input space.

        Returns the squared positive part of the mean cosine similarity
        between ``x`` and its transform ``g_x``. ``z_x`` and ``g_z_x`` are
        not used.
        """
        cos_sim = F.cosine_similarity(x, g_x, dim=-1).mean()
        return F.mse_loss(F.relu(cos_sim), torch.zeros_like(cos_sim))


    @staticmethod
    def _cosine_similarity(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return the mean cosine similarity along the last dimension (logged only)."""
        cos = F.cosine_similarity(x, y, dim=-1)
        return cos.mean()

    def _ensure_wandb(self):
        """Start a Weights & Biases run if logging is not active.

        The run is offline unless ``WANDB_MODE`` says otherwise; see
        :func:`mirror.utils.runtime.get_wandb_mode`.
        """
        if self._wandb_active:
            return

        wandb.init(
            project=f"symmetry_{self.exp_name}",
            name=self._run_name,
            config=self.wandb_config,
            mode=get_wandb_mode(),
        )
        self._wandb_active = True


    def _log_to_wandb(self, step: int, log):
        """Log metrics to Weights & Biases every ``wandb_log_interval`` steps.

        Args:
            step: Current training step.
            log: Metrics or media to log.
        """
        self._ensure_wandb()

        if log and step % self.wandb_log_interval == 0:
            wandb.log(log, step=step)


    def _save_checkpoint(self, step) -> None:
        """Save the autoencoders, group, and discriminator for one step.

        The run config is saved once, next to the per-step folders.

        Args:
            step: Current training step.
        """
        if self.seed is not None:
            root = f"data/symmetry_models/{self.exp_name}/seed_{self.seed}"
        else:
            root = f"data/symmetry_models/{self.exp_name}/{self._run_name}"
        folder = f"{root}/{step}"
        os.makedirs(folder, exist_ok=True)
        torch.save(self.obs_autoencoder.state_dict(), f"{folder}/obs_autoencoder.pt")
        torch.save(self.action_autoencoder.state_dict(), f"{folder}/action_autoencoder.pt")
        torch.save(self.train_generator.state_dict(), f"{folder}/generator.pt")
        torch.save(self.discriminator.state_dict(), f"{folder}/discriminator.pt")
        if not self._config_saved:
            save_yaml_config(self.wandb_config, f"{root}/config.yaml")
            self._config_saved = True
