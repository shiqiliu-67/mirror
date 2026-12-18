"""Identity symmetry for plain behavior cloning (``--model bc``)."""

import torch
import torch.nn as nn
from mirror.utils.tensor import to_tensor
from mirror.networks.utils import freeze_network


class ObsTrivialExtractor(nn.Module):
    """Encode raw observations with the backbone; returns only ``obs_feature``."""

    def __init__(
        self,
        backbone: nn.Module,
        device: torch.device,
    ):
        """Initialize the ObsTrivialExtractor.

        Args:
            backbone: Frozen image backbone, or ``None`` to return raw observations instead of features.
            device: Torch device used for tensors and modules.
        """
        super().__init__()

        # Store the device and the networks.
        self.device = device
        self.backbone = backbone

        # Ensure eval mode.
        if self.backbone is not None:
            self.backbone = freeze_network(backbone).to(device)
            self.backbone.eval()

    @torch.inference_mode()
    def forward(self, obs_raw: torch.Tensor):
        """Encode raw observations with the backbone.

        Args:
            obs_raw: Mapping from observation mode to raw observation batch.

        Returns:
            Dictionary with ``obs_feature``.
        """
        # Encode the raw observations with the backbone.
        obs_raw = to_tensor(obs_raw, device=self.device, dtype=torch.float32)
        obs_feature = self.backbone(obs_raw)
        batch_obs_features = {"obs_feature": obs_feature}
        return batch_obs_features

    def train(self, mode: bool = True):
        """Set the module mode; the frozen submodules stay in evaluation mode.

        Args:
            mode: Whether to set training mode.
        """
        super().train(mode=mode)
        if self.backbone is not None:
            self.backbone.eval()


class ActionTrivialInverter(nn.Module):
    """Return the action batch unchanged."""

    def __init__(self):
        """Initialize the ActionTrivialInverter."""
        super().__init__()

    def forward(self, batch):
        """Return ``batch`` unchanged."""
        return batch
