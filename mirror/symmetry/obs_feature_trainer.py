"""Training utilities for raw observation feature autoencoders."""

import os
from datetime import datetime
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import wandb

from mirror.networks.utils import DummyOptimizer
from mirror.networks.discriminator import NLayerDiscriminator
from mirror.utils.schedule import general_interp
from mirror.utils.runtime import get_wandb_mode
from mirror.utils.tensor import to_numpy, to_tensor


class ObsFeatureTrainer:
    """Train and evaluate a raw-observation autoencoder with optional GAN loss."""


    # Construction.


    def __init__(
        self,
        exp_name: str,
        obs_mode: str,
        obs_raw_autoencoder: nn.Module,
        obs_raw_normalizer: nn.Module,
        train_dataset: Any,
        eval_dataset: Any,
        device: torch.device,
        seed,
        vis_obs_raw_func=None,

        # Hyper-parameters.
        num_steps: int = 1_000,
        lr_autoencoder: float = 2e-4,
        lr_discriminator: float = 1e-4,
        obs_beta: float = 1e-3,
        l2_warmup_steps: int = 2_000,
        recon_warmup_steps: int = 0,
        adv_warmup_steps: int = 2_000,
        beta_warmup_steps: int = 2_000,
        batch_size: int = 128,
        recon_loss_type: str = "l1",
        adv_loss_type: str = "hinge",
        w_perceptual: float = 2.0,
        w_adversarial: float = 0.1,
        use_adv: bool = True,
        discriminator_hidden_dims: tuple = (16, 32, 64, 128),

        # Wandb.
        wandb_config: Optional[Dict[str, Any]] = None,
        wandb_log_interval: int = 1,
        wandb_log_image_interval: int = 100,
        wandb_log_image_warmup: int = 5000,
        wandb_log_image_interval_max: int = 2000,

        # Evaluation and saving.
        eval_interval: int = 100,
        save_interval: int = 2000,
    ):
        """Initialize the observation feature trainer.

        Args:
            exp_name: Experiment name used for checkpoints and logs.
            obs_mode: Observation mode being trained.
            obs_raw_autoencoder: Autoencoder that maps raw observations to
                latent features and reconstructions.
            obs_raw_normalizer: Normalizer for raw observation tensors.
            train_dataset: Dataset used for optimization batches.
            eval_dataset: Dataset used for evaluation and visualization.
            device: Torch device used for tensors and modules.
            seed: Random seed.
            vis_obs_raw_func: Optional function that converts raw observations
                to images for logging.
            num_steps: Number of optimization steps.
            lr_autoencoder: Learning rate for the autoencoder.
            lr_discriminator: Learning rate for the discriminator.
            obs_beta: Final KL-divergence weight.
            l2_warmup_steps: Steps used to fade out L2 reconstruction
                warmup.
            recon_warmup_steps: Steps before adversarial training begins.
            adv_warmup_steps: Steps used to ramp in GAN losses.
            beta_warmup_steps: Steps used to ramp in KL loss.
            batch_size: Batch size for train, eval, and visualization loaders.
            recon_loss_type: Reconstruction loss type.
            adv_loss_type: GAN objective type.
            w_perceptual: Feature-matching loss weight.
            w_adversarial: Adversarial loss weight.
            use_adv: Whether to train with discriminator losses.
            discriminator_hidden_dims: Hidden channel sizes for the
                discriminator.
            wandb_config: Optional Weights & Biases run configuration.
            wandb_log_interval: Scalar logging interval.
            wandb_log_image_interval: Image logging interval.
            wandb_log_image_warmup: Step at which image logging starts.
            wandb_log_image_interval_max: Maximum image logging interval after
                schedule growth.
            eval_interval: Evaluation interval in training steps.
            save_interval: Checkpoint interval in training steps.
        """
        super().__init__()

        # Save components.
        self.exp_name = exp_name
        self.obs_mode = obs_mode
        self.obs_raw_autoencoder = obs_raw_autoencoder.to(device)
        self.obs_raw_normalizer = obs_raw_normalizer.to(device)
        self.train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
        )
        self.eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
        )
        self.vis_dataloader = DataLoader(
            eval_dataset,
            batch_size=4,
            shuffle=True,
            pin_memory=True,
        )
        self.vis_obs_raw_func = vis_obs_raw_func
        self.train_data_iter = iter(self.train_dataloader)
        self.eval_data_iter = iter(self.eval_dataloader)
        self.vis_data_iter = iter(self.vis_dataloader)
        self.device = device
        self.seed = seed

        # Hyper-parameters.
        self.num_steps = num_steps
        self.batch_size = batch_size
        self.lr_autoencoder = lr_autoencoder
        self.lr_discriminator = lr_discriminator
        self.wandb_config = wandb_config or {}
        self.wandb_log_interval = wandb_log_interval
        self.wandb_log_image_interval = wandb_log_image_interval
        self.wandb_log_image_warmup = wandb_log_image_warmup
        self.wandb_log_image_interval_max = wandb_log_image_interval_max
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.obs_beta = obs_beta
        self.beta_warmup_steps = beta_warmup_steps
        self.l2_warmup_steps = l2_warmup_steps
        self.recon_warmup_steps = recon_warmup_steps
        self.adv_warmup_steps = adv_warmup_steps
        self.adv_loss_type = adv_loss_type
        self.recon_loss_type = recon_loss_type
        self.w_perceptual = w_perceptual
        self.w_adversarial = w_adversarial

        # Discriminator.
        self.use_adv = use_adv
        if use_adv:
            self.discriminator = NLayerDiscriminator(
                input_dim=self.obs_raw_autoencoder.in_shape[0],
                hidden_dims=discriminator_hidden_dims,
            ).to(self.device)
            self.discriminator.set_normalizer(self.obs_raw_normalizer)

        # Optimizers.
        self.opt_obs_raw_autoencoder = self._init_optimizer(self.obs_raw_autoencoder, Adam, lr=self.lr_autoencoder)
        if use_adv:
            self.opt_discriminator = self._init_optimizer(self.discriminator, Adam, lr=self.lr_discriminator, betas=(0.5, 0.999))

        # Book-keeping state.
        self._wandb_active = False
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        if self.seed is not None:
            self._run_name = f"run_seed_{self.seed}_{timestamp}"
        else:
            self._run_name = f"run_{timestamp}"

    # Initialization helpers.

    def _init_optimizer(self, network, optimizer, **kwargs):
        """Create an optimizer or a dummy optimizer for frozen networks.

        Args:
            network: Module whose parameters should be optimized.
            optimizer: Optimizer class to instantiate.
            **kwargs: Additional keyword arguments.

        Returns:
            Optimizer instance, or :class:`DummyOptimizer` if no parameters
            require gradients.
        """
        if any(p.requires_grad for p in network.parameters()):
            return optimizer(network.parameters(), **kwargs)
        else:
            return DummyOptimizer()


    # Parameter scheduling.

    def _get_scheduled_param(self, step, name):
        """Return a scheduled training scalar for the current step.

        Args:
            step: Current training step.
            name: Name of the schedule to evaluate.

        Returns:
            Scheduled scalar value.

        Raises:
            ValueError: If ``name`` is not a supported schedule.
        """
        if name == "beta_obs":
            return general_interp(
                x=step,
                xp=[0, self.beta_warmup_steps],
                fp=[0, self.obs_beta],
                methods=["linear"]
            )
        elif name == "adv_scale":
            return general_interp(
                x=step,
                xp=[0, self.recon_warmup_steps, self.recon_warmup_steps + self.adv_warmup_steps],
                fp=[0, 0, 1.0],
                methods=["linear", "cosine"]
            )
        elif name == "l2":
            return general_interp(
                x=step,
                xp=[0, self.l2_warmup_steps],
                fp=[1.0, 0.0],
                methods=["cosine"]
            )
        else:
            raise ValueError(f"{name} is not supported")

    def get_train_batch(self):
        """Return the next training batch, resetting the iterator if needed.

        Returns:
            Training batch moved to the configured device.
        """
        try:
            outs = next(self.train_data_iter)
        except StopIteration:
            # Reset the iterator when an epoch ends.
            self.train_data_iter = iter(self.train_dataloader)
            outs = next(self.train_data_iter)
        return to_tensor(outs, device=self.device, dtype=torch.float)

    def get_eval_batch(self):
        """Return the next evaluation batch, resetting the iterator if needed.

        Returns:
            Evaluation batch moved to the configured device.
        """
        try:
            outs = next(self.eval_data_iter)
        except StopIteration:
            # Reset the iterator when an epoch ends.
            self.eval_data_iter = iter(self.eval_dataloader)
            outs = next(self.eval_data_iter)
        return to_tensor(outs, device=self.device, dtype=torch.float)

    def get_vis_batch(self):
        """Return the next visualization batch, resetting the iterator if needed.

        Returns:
            Visualization batch moved to the configured device.
        """
        try:
            outs = next(self.vis_data_iter)
        except StopIteration:
            # Reset the iterator when an epoch ends.
            self.vis_data_iter = iter(self.vis_dataloader)
            outs = next(self.vis_data_iter)
        return to_tensor(outs, device=self.device, dtype=torch.float)

    def _train_discriminator(self, step):
        """Run one discriminator optimization step.

        Args:
            step: Current training step.

        Returns:
            Dictionary of discriminator metrics.
        """
        self.obs_raw_autoencoder.eval()
        self.discriminator.train()
        wandb_log = {}

        # Sample real data.
        real_data = self.get_train_batch()
        obs_data = real_data['obs_data']
        obs_target = real_data['obs_target']

        # Encode obs to latent space.
        with torch.no_grad():
            f_obs = self.obs_raw_autoencoder(obs_data)

        # Get discriminator loss.
        d_real = self.discriminator(obs_target)
        d_fake = self.discriminator(f_obs['x_recon'].detach())
        discriminator_loss = self.discriminator.discriminator_loss(
            d_real=d_real,
            d_fake=d_fake,
            loss_type=self.adv_loss_type,
        )

        # Update parameters.
        self.opt_discriminator.zero_grad()
        discriminator_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=1.0)
        self.opt_discriminator.step()
        wandb_log["GAN Discriminator/loss"] = discriminator_loss.item()
        return wandb_log

    def _train_generator(self, step):
        """Run one autoencoder/generator optimization step.

        Args:
            step: Current training step.

        Returns:
            Dictionary of generator, reconstruction, and latent statistics.
        """
        # Set training mode.
        self.obs_raw_autoencoder.train()
        if self.use_adv:
            self.discriminator.eval()
        wandb_log = {}

        # Sample observation.
        real_data = self.get_train_batch()
        obs_data = real_data['obs_data']
        obs_target = real_data['obs_target']

        # Compute Losses.
        loss = 0.0
        f_obs = self.obs_raw_autoencoder(obs_data)

        # Get the L2 loss weight.
        if self.recon_loss_type == "l1":
            l2_scale = self._get_scheduled_param(step, "l2")
            wandb_log[f"Observation/VAE Reconstruction L2 Warmup"] = l2_scale.item()
        else:
            l2_scale = 0.0

        # Get the reconstruction loss (l1)
        loss_obs_recon = self.obs_raw_autoencoder.get_recon_loss(
            x=obs_target,
            x_recon=f_obs['x_recon'],
            loss_type=self.recon_loss_type,
        )
        if l2_scale > 0:
            loss_l2 = self.obs_raw_autoencoder.get_recon_loss(
                x=obs_target,
                x_recon=f_obs['x_recon'],
                loss_type="l2"
            )
        else:
            loss_l2 = 0.0

        loss += loss_obs_recon * (1 - l2_scale) + loss_l2 * l2_scale
        wandb_log[f"Observation/VAE Reconstruction {self.recon_loss_type} Loss"] = loss_obs_recon.item()

        # Get the KLD loss.
        loss_obs_kld = self.obs_raw_autoencoder.get_kld_loss(
            mu=f_obs['mu'],
            logvar=f_obs['logvar'],
            x=obs_target,
        )
        obs_beta = self._get_scheduled_param(step, "beta_obs")
        loss += obs_beta * loss_obs_kld
        wandb_log[f"Observation/VAE KLD Loss"] = loss_obs_kld.item()
        wandb_log[f"Observation/VAE Beta"] = obs_beta.item()

        # Cycle Consistency Loss.
        recon_obs, _ = self.obs_raw_autoencoder.encode(f_obs['x_recon'])
        loss_cycle_obs = F.mse_loss(recon_obs, f_obs['mu'])
        loss += loss_cycle_obs
        wandb_log["Observation/Cycle Consistency Loss"] = loss_cycle_obs.item()

        # Compute GAN loss.
        if self.use_adv:
            adv_scale = self._get_scheduled_param(step, "adv_scale")
            w_perceptual = adv_scale * self.w_perceptual
            w_adversarial = adv_scale * self.w_adversarial
            wandb_log["GAN Generator/GAN Weight Scale"] = adv_scale.item()

            # Compute perceptual loss.
            _, d_real_features = self.discriminator(obs_target, return_features=True)
            d_fake, d_fake_features = self.discriminator(f_obs['x_recon'], return_features=True)

            loss_perception = self.discriminator.feature_matching_loss(
                real_features=d_real_features,
                fake_features=d_fake_features,
                loss_type="l1"
            )
            wandb_log["GAN Generator/Perceptual Loss"] = loss_perception.item()

            # Compute adversarial loss.
            loss += w_perceptual * loss_perception
            loss_nll = loss_obs_recon +  w_perceptual * loss_perception

            loss_adv = self.discriminator.generator_loss(
                d_fake=d_fake,
                loss_type=self.adv_loss_type,
            )
            wandb_log["GAN Generator/Adversarial Loss"] = loss_adv.item()

            # Compute the adaptive weight of the generator loss.
            last_layer = self.obs_raw_autoencoder.get_last_layer()
            adaptive_weight = self.calculate_adaptive_weight(loss_nll, loss_adv, last_layer=last_layer)
            loss += w_adversarial * adaptive_weight * loss_adv
            wandb_log["GAN Generator/Adversarial Weight"] = adaptive_weight.item()

        # Log total loss.
        wandb_log["Observation/Total Loss"] = loss.item()

        # Stats Logging.
        # Record the latent mean and std.
        wandb_log["Stats/Observation Mu Mean"] = self.obs_raw_autoencoder.running_mu_mean.mean().item()
        wandb_log["Stats/Observation Mu Std"] = self.obs_raw_autoencoder.running_mu_std.mean().item()

        # Record the x mean and std.
        wandb_log["Stats/Observation Mean"] = self.obs_raw_autoencoder.running_x_mean.mean().item()
        wandb_log["Stats/Observation Std"] = self.obs_raw_autoencoder.running_x_std.mean().item()

        # Weight Update.
        self.opt_obs_raw_autoencoder.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.obs_raw_autoencoder.parameters(), max_norm=1.0)
        self.opt_obs_raw_autoencoder.step()

        return wandb_log

    # Adapted from taming-transformers (taming/modules/losses/vqperceptual.py,
    # https://github.com/CompVis/taming-transformers).
    # Copyright (c) 2020 Patrick Esser and Robin Rombach and Björn Ommer.
    # MIT License; see licenses/LICENSE-taming-transformers.txt.
    def calculate_adaptive_weight(self, nll_loss, generator_loss, last_layer):
        """Compute the adaptive discriminator weight from gradient norms.

        Args:
            nll_loss: Reconstruction/perceptual loss used as the reference.
            generator_loss: Adversarial generator loss.
            last_layer: Autoencoder layer used for gradient comparison.

        Returns:
            Detached scalar weight for the adversarial loss.
        """
        nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
        g_grads = torch.autograd.grad(generator_loss, last_layer, retain_graph=True)[0]

        adaptive_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        adaptive_weight = torch.clamp(adaptive_weight, 0.0, 1e4).detach()
        return adaptive_weight


    # Main training loop.


    def train(self):
        """Run the full training loop with evaluation, logging, and checkpoints."""
        for step in tqdm(range(self.num_steps + 1), smoothing=0.0):
            wandb_log = {}

            # Train the discriminator.
            if self.use_adv:
                for _ in range(1):
                    log = self._train_discriminator(step)
                wandb_log.update(log)

            # Train the generator.
            for _ in range(1):
                log = self._train_generator(step)
            wandb_log.update(log)

            # Evaluation.
            if step % self.eval_interval == 0:
                log = self.eval()
                wandb_log.update(log)

            # Visualization.
            if step % self.wandb_log_image_interval== 0:
                log = self.eval_vis()
                wandb_log.update(log)
                # Update the image log interval.
                if step >= self.wandb_log_image_warmup:
                    self.wandb_log_image_interval = int(min(
                        self.wandb_log_image_interval * 2,
                        self.wandb_log_image_interval_max,
                    ))

            # Save checkpoint.
            if step % self.save_interval == 0:
                self._save_checkpoint(step)

            # Log to wandb.
            self._log_to_wandb(step, wandb_log)


    # Evaluation methods.


    @torch.inference_mode()
    def eval(self):
        """Evaluate reconstruction losses on one held-out batch.

        Returns:
            Dictionary of scalar metrics ready for logging.
        """
        # Set evaluation mode.
        self.obs_raw_autoencoder.eval()
        wandb_log = {}

        # Sample real data.
        eval_data = self.get_eval_batch()
        obs_data = eval_data['obs_data']
        obs_target = eval_data['obs_target']
        f_obs = self.obs_raw_autoencoder(obs_data)

        # Get the reconstruction loss.
        loss_obs_recon = self.obs_raw_autoencoder.get_recon_loss(
            x=obs_target,
            x_recon=f_obs['x_recon'],
            loss_type=self.recon_loss_type
        )

        # Get the kld loss.
        loss_obs_kld = self.obs_raw_autoencoder.get_kld_loss(
            mu=f_obs['mu'],
            logvar=f_obs['logvar'],
            x=obs_target,
        )

        # Log mse loss.
        wandb_log[f"Evaluation/VAE Reconstruction {self.recon_loss_type} Loss"] = loss_obs_recon.item()
        wandb_log[f"Evaluation/VAE KLD Loss"] = loss_obs_kld.item()

        return wandb_log

    @torch.inference_mode()
    def eval_vis(self):
        """Create reconstruction visualizations for a held-out batch.

        Returns:
            Dictionary of image artifacts ready for logging.
        """
        # Set evaluation mode.
        self.obs_raw_autoencoder.eval()
        wandb_log = {}

        # Sample real data.
        eval_data = self.get_vis_batch()
        obs_data = eval_data['obs_data']
        obs_target = eval_data['obs_target']
        f_obs = self.obs_raw_autoencoder(obs_data)

        # Convert targets, inputs, and reconstructions to displayable images.
        x_target_vis = self.vis_obs_raw_func({self.obs_mode: to_numpy(obs_target)})[self.obs_mode]
        x_vis = self.vis_obs_raw_func({self.obs_mode: to_numpy(f_obs['x'])})[self.obs_mode]
        x_recon_vis = self.vis_obs_raw_func({self.obs_mode: to_numpy(f_obs['x_recon'])})[self.obs_mode]
        image = self.log_obs_grid(x_target_vis, x_vis, x_recon_vis, n=4)
        wandb_log[f"Evaluation/Visualization"] = image

        return wandb_log


    def log_obs_grid(self, obs_target, obs, obs_recon, n=4):
        """Plot targets, inputs, and reconstructions side by side.

        Args:
            obs_target: Target images.
            obs: Input images.
            obs_recon: Reconstructed images.
            n: Number of samples (rows) to plot.

        Returns:
            ``wandb.Image`` of an ``n x 3`` grid with one sample per row.
        """
        fig, axs = plt.subplots(n, 3, figsize=(6, 2*n))
        for ax in axs.flatten():
            ax.axis("off")

        axs[0, 0].set_title("Obs GT")
        axs[0, 1].set_title("Obs Input")
        axs[0, 2].set_title("Recon Obs")

        for i in range(n):
            axs[i, 0].imshow(obs_target[i])
            axs[i, 1].imshow(obs[i])
            axs[i, 2].imshow(obs_recon[i])
        image = wandb.Image(fig)
        plt.close()
        return image


    # Logging and checkpointing.

    def _ensure_wandb(self):
        """Start a Weights & Biases run if logging is not active.

        The run is offline unless ``WANDB_MODE`` says otherwise; see
        :func:`mirror.utils.runtime.get_wandb_mode`.
        """
        if self._wandb_active:
            return

        wandb.init(
            project=f"obs_feature_{self.exp_name}",
            name=self._run_name,
            config=self.wandb_config,
            mode=get_wandb_mode(),
        )
        self._wandb_active = True

    def _log_to_wandb(self, step: int, log):
        """Log selected metrics to Weights & Biases.

        Args:
            step: Current training step.
            log: Metrics or media artifacts to log.
        """
        self._ensure_wandb()
        wandb_log = {}

        if step % self.wandb_log_interval == 0:
            wandb_log.update(log)

        if wandb_log:
            wandb.log(wandb_log, step=step)

    def _save_checkpoint(self, step) -> None:
        """Save the observation autoencoder checkpoint for one step.

        Args:
            step: Current training step.
        """
        if self.seed is not None:
            root = f"data/obs_feature_models/{self.exp_name}/{self.obs_mode}/seed_{self.seed}/{step}"
        else:
            root = f"data/obs_feature_models/{self.exp_name}/{self.obs_mode}/{self._run_name}/{step}"
        os.makedirs(root, exist_ok=True)
        torch.save(self.obs_raw_autoencoder.state_dict(), f"{root}/obs_raw_autoencoder.pt")
