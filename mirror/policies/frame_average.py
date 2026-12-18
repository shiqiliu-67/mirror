"""Policies that average action predictions over latent symmetry frames."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameAveragePolicy(nn.Module):
    """Predict actions by averaging inverse-transformed symmetry-frame outputs."""

    def __init__(
        self,
        obs_feature_dim,
        action_dim,
        action_inverter,
        init_log_std=-0.5,
    ):
        """Initialize the frame-averaging latent policy.

        Args:
            obs_feature_dim: Dimension of each latent observation feature.
            action_dim: Dimension of the action vector.
            action_inverter: Module that maps group-frame action means back to
                the canonical action frame.
            init_log_std: Initial bias value for the log-standard-deviation
                head.
        """
        super().__init__()

        # Symmetry parameters.
        self.action_inverter = action_inverter

        self.mlp = nn.Sequential(
            nn.Linear(obs_feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        self.mu_head = nn.Linear(64, action_dim)
        self.log_std_head = nn.Linear(64, action_dim)
        with torch.no_grad():
            nn.init.zeros_(self.mu_head.weight)
            nn.init.zeros_(self.log_std_head.weight)
            nn.init.zeros_(self.mu_head.bias)
            nn.init.constant_(self.log_std_head.bias, init_log_std)

    def _forward_mlp(self, obs_feature):
        """Predict an action distribution in one latent observation frame.

        Args:
            obs_feature: Latent observation feature tensor.

        Returns:
            Tuple containing the squashed action mean and log standard
            deviation for the frame.
        """
        x = self.mlp(obs_feature)
        mu = self.mu_head(x)
        log_std = self.log_std_head(x)
        return F.tanh(mu), log_std

    def forward(self, batch):
        """Average action predictions over all observation frames in a batch.

        Args:
            batch: Mapping with ``obs_feature`` plus optional numbered
                ``obs_feature_{i}`` tensors.

        Returns:
            Tuple of canonical-frame action mean and clipped log standard
            deviation.
        """
        # Get observation raw group frames.
        action_mu = {}
        action_log_std = {}
        idx = 0
        while True:
            # Get the observation feature.
            obs_name = f'obs_feature_{idx}' if idx > 0 else 'obs_feature'
            action_name = f'action_{idx}' if idx > 0 else 'action'
            if obs_name not in batch:
                break
            obs_feature = batch[obs_name]

            # Get the action mean and log std for transformed obs feature.
            mu, log_std = self._forward_mlp(obs_feature)
            action_mu[action_name] = mu
            action_log_std[action_name] = log_std

            # Update index.
            idx += 1

        # Inverse-transform the action means with the inverter.
        g_inv_action = self.action_inverter(batch=action_mu)

        # Average over all group transformations.
        action_mu_list = list(g_inv_action.values())
        action_log_std_list = list(action_log_std.values())
        mu = torch.mean(torch.stack(action_mu_list, dim=1), dim=1)               # (B, D_action)
        log_std = torch.mean(torch.stack(action_log_std_list, dim=1), dim=1)     # (B, D_action)
        log_std = torch.clamp(log_std, -20, 2)
        return mu, log_std
