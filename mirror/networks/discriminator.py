"""Discriminators and adversarial losses.

``NLayerDiscriminator`` is the patch-based image discriminator of stage 1.
``SymmetryDiscriminator`` scores ``(obs, action, obs_next, reward)``
transitions in stage 2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from mirror.networks.blocks import init_residual_net
from typing import Dict


def discriminator_ls_loss(d_real, d_fake, real_label=1.0, fake_label=0.0):
    """Least-squares GAN discriminator loss.

    Args:
        d_real: Discriminator scores (no sigmoid) for real samples.
        d_fake: Discriminator scores for generated samples.
        real_label: Target score for real samples.
        fake_label: Target score for generated samples.

    Returns:
        Scalar loss.
    """
    # 0.5 * E[(D(x) - 1)^2] + 0.5 * E[(D(G(z)) - 0)^2].
    loss_real = 0.5 * (d_real - real_label).pow(2).mean()
    loss_fake = 0.5 * (d_fake - fake_label).pow(2).mean()
    return loss_real + loss_fake


def generator_ls_loss(d_fake, real_label=1.0):
    """Least-squares GAN generator loss.

    Args:
        d_fake: Discriminator scores (no sigmoid) for generated samples.
        real_label: Target score that the generator pushes ``d_fake`` toward.

    Returns:
        Scalar loss.
    """
    # 0.5 * E[(D(G(z)) - 1)^2].
    return 0.5 * (d_fake - real_label).pow(2).mean()


def discriminator_hinge_loss(d_real, d_fake):
    """Hinge discriminator loss.

    Args:
        d_real: Discriminator scores for real samples. Every element (for
            example, every image patch) counts as one score.
        d_fake: Discriminator scores for generated samples.

    Returns:
        Scalar loss ``0.5 * (mean(relu(1 - d_real)) + mean(relu(1 + d_fake)))``.
    """
    # Each element in d_real/d_fake is one patch score.
    loss_real = F.relu(1.0 - d_real).mean()
    loss_fake = F.relu(1.0 + d_fake).mean()
    return 0.5 * (loss_real + loss_fake)


def generator_hinge_loss(d_fake):
    """Hinge generator loss.

    Args:
        d_fake: Discriminator scores for generated samples.

    Returns:
        Scalar loss ``-mean(d_fake)``.
    """
    return -d_fake.mean()


def discriminator_ns_loss(d_real, d_fake):
    """Non-saturating (logistic) discriminator loss.

    Args:
        d_real: Discriminator logits for real samples (target 1).
        d_fake: Discriminator logits for generated samples (target 0).

    Returns:
        Scalar loss: the mean of the two binary cross-entropies.
    """
    # Targets: real -> 1, fake -> 0.
    real_targets = torch.ones_like(d_real)
    fake_targets = torch.zeros_like(d_fake)

    # BCEWithLogitsLoss averages over all elements (patches + batch)
    loss_real = F.binary_cross_entropy_with_logits(d_real, real_targets)
    loss_fake = F.binary_cross_entropy_with_logits(d_fake, fake_targets)

    return (loss_real + loss_fake) * 0.5


def generator_ns_loss(d_fake):
    """Non-saturating generator loss.

    Args:
        d_fake: Discriminator logits for generated samples.

    Returns:
        Scalar binary cross-entropy of ``d_fake`` against target 1.
    """
    real_targets_for_g = torch.ones_like(d_fake)
    return F.binary_cross_entropy_with_logits(d_fake, real_targets_for_g)


class NLayerDiscriminator(nn.Module):
    """Convolutional image discriminator that outputs one logit per image patch."""

    def __init__(self, input_dim, hidden_dims, use_spectral_norm=True):
        """Initialize the discriminator.

        Args:
            input_dim: Number of input channels.
            hidden_dims: Output channels of the 4x4 convolution layers. All use
                stride 2, except the last one when there are two or more.
            use_spectral_norm: Whether to apply spectral normalization to every
                convolution.
        """
        super().__init__()
        kernel_size, padding = 4, 1

        def sn(layer):
            """Wrap ``layer`` with spectral normalization if it is enabled."""
            return spectral_norm(layer) if use_spectral_norm else layer

        # Blocks.
        layers = [
            nn.Sequential(
                sn(nn.Conv2d(input_dim, hidden_dims[0], kernel_size, stride=2, padding=padding)),
                nn.LeakyReLU(0.2, True),
            )
        ]
        for n in range(1, len(hidden_dims)):
            stride = 1 if n == len(hidden_dims) - 1 else 2
            layers.append(
                nn.Sequential(
                    sn(nn.Conv2d(hidden_dims[n - 1], hidden_dims[n], kernel_size, stride=stride, padding=padding)),
                    nn.LeakyReLU(0.2, True),
                )
            )
        self.layers = nn.ModuleList(layers)

        # Final conv to 1-channel logits.
        self.final = sn(nn.Conv2d(hidden_dims[-1], 1, kernel_size, stride=1, padding=padding))

        # Set by set_normalizer().
        self.normalizer = None

        # Initialize weights.
        self.apply(init_residual_net(nn.LeakyReLU(0.2, True)))

    def set_normalizer(self, normalizer):
        """Set the normalizer applied to the input images.

        Args:
            normalizer: ``Normalizer`` of the observation mode.
        """
        self.normalizer = normalizer

    def forward(self, x, return_features=False):
        """Score the patches of a batch of images.

        Args:
            x: Images ``[B, C, H, W]`` before normalization.
            return_features: Whether to also return the intermediate activations.

        Returns:
            Patch logits ``[B, 1, H', W']``. With ``return_features``, a tuple of
            the logits and the list of activations of the convolution layers.
        """
        features = []
        h = self.normalizer.normalize(x)
        for layer in self.layers:
            h = layer(h)
            features.append(h)
        h = self.final(h)

        if return_features:
            # Return the logits and the activations of the convolution layers.
            return h, features
        else:
            # Return only the logits.
            return h

    def generator_loss(self, d_fake, loss_type="hinge"):
        """Generator loss for the logits of generated images.

        Args:
            d_fake: Discriminator logits for generated images.
            loss_type: ``"hinge"`` or ``"ns"`` (non-saturating).

        Returns:
            Scalar loss.

        Raises:
            ValueError: If ``loss_type`` is not supported.
        """
        if loss_type == "hinge":
            return generator_hinge_loss(d_fake)
        elif loss_type == "ns":
            return generator_ns_loss(d_fake)
        else:
            raise ValueError(f"Unsupported generator loss type: {loss_type}")

    def discriminator_loss(self, d_real, d_fake, loss_type="hinge"):
        """Discriminator loss for the logits of real and generated images.

        Args:
            d_real: Discriminator logits for real images.
            d_fake: Discriminator logits for generated images.
            loss_type: ``"hinge"`` or ``"ns"`` (non-saturating).

        Returns:
            Scalar loss.

        Raises:
            ValueError: If ``loss_type`` is not supported.
        """
        if loss_type == "hinge":
            return discriminator_hinge_loss(d_real=d_real, d_fake=d_fake)
        elif loss_type == "ns":
            return discriminator_ns_loss(d_real=d_real, d_fake=d_fake)
        else:
            raise ValueError(f"Unsupported discriminator loss type: {loss_type}")

    def feature_matching_loss(self, real_features, fake_features, loss_type="l1"):
        """Feature-matching loss between discriminator activations.

        Args:
            real_features: Activations for the real images. They are detached.
            fake_features: Activations for the reconstructed images.
            loss_type: ``"l1"`` or ``"l2"``.

        Returns:
            Distance between the activations, averaged over the layers.

        Raises:
            ValueError: If ``loss_type`` is not supported.
        """
        loss = 0.0
        for real_f, fake_f in zip(real_features, fake_features):
            if loss_type == "l1":
                loss += F.l1_loss(fake_f, real_f.detach()) / len(real_features)
            elif loss_type == "l2":
                loss += F.mse_loss(fake_f, real_f.detach()) / len(real_features)
            else:
                raise ValueError(f"Unsupported loss type: {loss_type}")
        return loss


class BaseDiscriminator(nn.Module):
    """Spectral-normalized MLP discriminator over a dictionary of vector inputs.

    Each input is embedded by its own linear layer. The concatenated
    embeddings go through an MLP with LeakyReLU activations that outputs one
    score per sample.
    """

    def __init__(
        self,
        input_dims: Dict[str, int],
        subnet_dim: int,
        hidden_dim: int,
        num_layers: int,
    ):
        """Initialize the discriminator.

        Args:
            input_dims: Mapping from input name to input dimension.
            subnet_dim: Embedding dimension of each input.
            hidden_dim: Width of the hidden layers.
            num_layers: Number of hidden layers (at least 1).
        """
        super().__init__()
        assert num_layers >= 1, "layers must be >= 1"
        self._keys = list(input_dims.keys())
        self.subnet_dim = subnet_dim
        self.subnets = nn.ModuleDict({
            k: spectral_norm(nn.Linear(dim, self.subnet_dim))
            for k, dim in input_dims.items()
        })
        in_dim = self.subnet_dim * len(self._keys)
        self.net = self.build_network(in_dim, hidden_dim, num_layers)
        self.apply(init_residual_net(nn.LeakyReLU(0.2, True)))

    def build_network(self, in_dim, hidden_dim, num_layers):
        """Build the MLP that maps the concatenated embeddings to one score.

        Args:
            in_dim: Dimension of the concatenated embeddings.
            hidden_dim: Width of the hidden layers.
            num_layers: Number of hidden layers.

        Returns:
            ``nn.Sequential`` network.
        """
        modules = [
            nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Linear(in_dim, hidden_dim)),
            nn.LeakyReLU(0.2, True),
        ]
        for _ in range(num_layers - 1):
            modules += [
                spectral_norm(nn.Linear(hidden_dim, hidden_dim)),
                nn.LeakyReLU(0.2, True)
            ]
        modules += [spectral_norm(nn.Linear(hidden_dim, 1))]
        return nn.Sequential(*modules)

    def forward(self, x):
        """Score a batch.

        Args:
            x: Mapping from input name to a ``[B, dim]`` tensor, with every key
                of ``input_dims``.

        Returns:
            Scores ``[B, 1]``.
        """
        # Embed each input, then score the concatenated embeddings.
        features = [self.subnets[k](x[k]) for k in self._keys]
        x = torch.cat(features, dim=-1)
        return self.net(x)


class SymmetryDiscriminator(nn.Module):
    """Discriminator over ``(obs, action, obs_next, reward)`` transitions.

    It combines a transition discriminator over the whole tuple with an
    observation discriminator that scores ``obs`` and ``obs_next``
    separately. The inputs are normalized with the normalizers set by the
    ``set_*_normalizer`` methods.
    """

    def __init__(
        self,
        obs_raw_space,
        obs_dim: int,
        action_dim: int,
        reward_dim: int,
        hidden_dim: int = 128,
        layers: int = 2,
        share_obs_subnet: bool = False,
        obs_norm_method="none",     # No normalization needed because observation is already a sphere latent.
        action_norm_method="none",     # No normalization needed because action is already bounded.
        reward_norm_method="standard",
    ):
        """Initialize the discriminator.

        Args:
            obs_raw_space: Raw observation space (stored, not used).
            obs_dim: Dimension of the observation features.
            action_dim: Dimension of the action.
            reward_dim: Dimension of the reward vector.
            hidden_dim: Width of the hidden layers. The transition
                discriminator embeds each input to ``hidden_dim // 4``.
            layers: Number of hidden layers.
            share_obs_subnet: Whether ``obs`` and ``obs_next`` share their
                embedding layer in the transition discriminator.
            obs_norm_method: Normalization method for observation features.
            action_norm_method: Normalization method for actions.
            reward_norm_method: Normalization method for rewards.
        """
        super().__init__()
        self.obs_raw_space = obs_raw_space
        self.obs_norm_method = obs_norm_method
        self.action_norm_method = action_norm_method
        self.reward_norm_method = reward_norm_method
        self.reward_dim = reward_dim

        # Transition discriminator over (obs, action, obs_next, reward).
        self.discriminator = BaseDiscriminator(
            input_dims={
                "obs": obs_dim,
                "action": action_dim,
                "obs_next": obs_dim,
                "reward": reward_dim,
            },
            subnet_dim=hidden_dim // 4,
            hidden_dim=hidden_dim,
            num_layers=layers,
        )
        if share_obs_subnet:
            self.discriminator.subnets["obs_next"] = self.discriminator.subnets["obs"]

        self.obs_normalizer = None
        self.action_normalizer = None
        self.reward_normalizer = None

        # Observation discriminator, applied to obs and obs_next separately.
        self.discriminator_obs = BaseDiscriminator(
            input_dims={"obs": obs_dim},
            subnet_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=layers,
        )

    def set_obs_normalizer(self, normalizer):
        """Set the normalizer for observation features."""
        self.obs_normalizer = normalizer

    def set_action_normalizer(self, normalizer):
        """Set the normalizer for actions."""
        self.action_normalizer = normalizer

    def set_reward_normalizer(self, normalizer):
        """Set the normalizer for reward vectors."""
        self.reward_normalizer = normalizer

    def forward(self, obs, action, reward, obs_next) -> torch.Tensor:
        """Score a batch of transitions.

        Args:
            obs: Observation features ``[B, obs_dim]``.
            action: Actions ``[B, action_dim]``.
            reward: Rewards, reshaped to ``[B, reward_dim]``.
            obs_next: Next observation features ``[B, obs_dim]``.

        Returns:
            Dictionary with the transition scores ``"transition"`` (``[B, 1]``) and the
            observation scores ``"obs"`` for ``obs`` and ``obs_next``
            (``[B, 2]``).
        """
        batch_size = action.shape[0]

        # Normalize inputs.
        obs_norm = self.obs_normalizer.normalize(obs, method=self.obs_norm_method)
        obs_next_norm = self.obs_normalizer.normalize(obs_next, method=self.obs_norm_method)
        action_norm = self.action_normalizer.normalize(action, method=self.action_norm_method)
        reward_norm = self.reward_normalizer.normalize(reward.view(batch_size, self.reward_dim), method=self.reward_norm_method)

        # Compute discriminator outputs.
        scores = {}
        score = self.discriminator({
            "obs": obs_norm,
            "action": action_norm,
            "obs_next": obs_next_norm,
            "reward": reward_norm.view(batch_size, self.reward_dim),
        })
        d_obs = self.discriminator_obs({"obs": obs_norm})
        d_obs_next = self.discriminator_obs({"obs": obs_next_norm})
        scores["transition"] = score
        scores["obs"] = torch.cat([d_obs, d_obs_next], dim=-1)

        # Return discriminator outputs.
        return scores

    def generator_loss(self, d_fake, loss_type="hinge"):
        """Generator loss for the scores of transformed transitions.

        Args:
            d_fake: Discriminator scores for transformed transitions.
            loss_type: ``"hinge"``, ``"ns"`` (non-saturating) or ``"ls"`` (least
                squares).

        Returns:
            Scalar loss.

        Raises:
            ValueError: If ``loss_type`` is not supported.
        """
        if loss_type == "hinge":
            return generator_hinge_loss(d_fake)
        elif loss_type == "ns":
            return generator_ns_loss(d_fake)
        elif loss_type == "ls":
            return generator_ls_loss(d_fake)
        else:
            raise ValueError(f"Unsupported generator loss type: {loss_type}")

    def discriminator_loss(self, d_real, d_fake, loss_type="hinge"):
        """Discriminator loss for the scores of real and transformed transitions.

        Args:
            d_real: Discriminator scores for real transitions.
            d_fake: Discriminator scores for transformed transitions.
            loss_type: ``"hinge"``, ``"ns"`` (non-saturating) or ``"ls"`` (least
                squares).

        Returns:
            Scalar loss.

        Raises:
            ValueError: If ``loss_type`` is not supported.
        """
        if loss_type == "hinge":
            return discriminator_hinge_loss(d_real, d_fake)
        elif loss_type == "ns":
            return discriminator_ns_loss(d_real, d_fake)
        elif loss_type == "ls":
            return discriminator_ls_loss(d_real, d_fake)
        else:
            raise ValueError(f"Unsupported discriminator loss type: {loss_type}")
