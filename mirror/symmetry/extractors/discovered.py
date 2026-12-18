"""Apply a learned (discovered) symmetry to observations and actions.

A group element acts through the symmetry model: inputs are encoded by the
autoencoders, the equivariant part of the latent is transformed by the group
representation, and the result is decoded. Outputs are dictionaries: the
untransformed ``obs_feature`` or ``action`` plus one ``obs_feature_{i}`` or
``action_{i}`` entry per element ``i`` of a finite group. Element 0 (the
identity) is included only with ``include_trivial_features``.
"""

import torch
import torch.nn as nn
from mirror.utils.tensor import to_tensor
from mirror.networks.utils import freeze_network


class ObsDiscoveredExtractor(nn.Module):
    """Observation features under every group element, for frame averaging and evaluation.

    Each transformed raw observation is encoded by the backbone. Without a
    backbone, the raw observations ``obs_raw`` and ``obs_raw_{i}`` are
    returned instead.
    """

    def __init__(
        self,
        backbone: nn.Module,
        obs_raw_autoencoder: nn.Module,
        obs_autoencoder: nn.Module,
        action_autoencoder: nn.Module,
        generator: nn.Module,
        lie_dim: int,
        num_equiv_obs: int,
        device: torch.device,
        include_trivial_features: bool = False,
    ):
        """Initialize the ObsDiscoveredExtractor.

        Args:
            backbone: Frozen image backbone, or ``None`` to return raw observations instead of features.
            obs_raw_autoencoder: Stage 1 raw-observation autoencoder.
            obs_autoencoder: Observation-feature autoencoder of the symmetry model.
            action_autoencoder: Action autoencoder of the symmetry model.
            generator: Cyclic group whose elements are enumerated.
            lie_dim: Dimension of each equivariant latent block.
            num_equiv_obs: Number of equivariant blocks in the observation latent.
            device: Torch device used for tensors and modules.
            include_trivial_features: Whether to also output element 0 (the identity).
        """
        super().__init__()

        # Store the device and the networks.
        self.device = device
        self.obs_raw_autoencoder = freeze_network(obs_raw_autoencoder).to(device)
        self.obs_autoencoder = freeze_network(obs_autoencoder).to(device)
        self.action_autoencoder = freeze_network(action_autoencoder).to(device)
        self.generator = freeze_network(generator).to(device)
        self.backbone = backbone

        # Ensure eval mode.
        if self.backbone is not None:
            self.backbone = freeze_network(backbone).to(device)
            self.backbone.eval()
        self.obs_raw_autoencoder.eval()
        self.obs_autoencoder.eval()
        self.action_autoencoder.eval()
        self.generator.eval()

        # Symmetry parameters.
        self.lie_dim = lie_dim
        self.num_equiv_obs = num_equiv_obs
        self.include_trivial_features = include_trivial_features

    def latent_group_transform(self, z, g_matrices, num_equiv):
        """Transform the equivariant part of ``z`` by ``g_matrices`` and keep the invariant part.

        Args:
            z: Latent batch of shape ``(B, D)``.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.
            num_equiv: Number of equivariant blocks of size ``lie_dim``.

        Returns:
            Transformed latent batch of shape ``(B, D)``.
        """
        # Split the latent into equivariant and invariant parts.
        batch_size = z.shape[0]
        idx = num_equiv * self.lie_dim
        z_equiv, z_invar = z[:, :idx], z[:, idx:]
        z_equiv = z[:, :idx].reshape(batch_size, num_equiv, self.lie_dim)

        # Transform the equivariant latent with generator.
        if z_equiv.numel() > 0:
            g_z_equiv = self.generator(z_equiv, g_matrices)
            g_z_equiv = g_z_equiv.reshape(batch_size, num_equiv * self.lie_dim)
            g_z = torch.cat([g_z_equiv, z_invar], dim=-1)
        else:
            g_z = z_invar

        return g_z

    @torch.inference_mode()
    def forward(self, obs_raw: torch.Tensor):
        """Compute the observation features under every group element.

        Args:
            obs_raw: Mapping from observation mode to raw observation batch.

        Returns:
            Dictionary with ``obs_feature`` (untransformed) and ``obs_feature_{i}``
            for each element ``i``. Without a backbone, the raw observations
            ``obs_raw`` and ``obs_raw_{i}`` instead.
        """
        # Encode the raw observations with the backbone.
        obs_raw = to_tensor(obs_raw, device=self.device, dtype=torch.float32)
        if self.backbone is not None:
            obs_feature = self.backbone(obs_raw)
            batch_obs_features = {"obs_feature": obs_feature}
            B = obs_feature.shape[0]
            dtype = obs_feature.dtype
        else:
            batch_obs_features = {"obs_raw": obs_raw}
            first_value = next(iter(obs_raw.values()))
            B = first_value.shape[0]
            dtype = torch.float32

        # Encode the raw observations.
        obs, _ = self.obs_raw_autoencoder.encode(obs_raw)
        z_obs, _ = self.obs_autoencoder.encode(obs)

        order = self.generator.order

        start = 1
        if self.include_trivial_features:
            start = 0

        for i in range(start, order):
            # Sample symmetry transformations.
            g_matrices = self.generator.get_g_matrices(
                batch_size=B, idx=i, device=self.device, dtype=dtype
            )

            # Transform the latent obs with group g.
            g_z_obs = self.latent_group_transform(
                z_obs, g_matrices, self.num_equiv_obs
            )

            # Decode the transformed latent obs.
            g_obs = self.obs_autoencoder.decode(g_z_obs)

            # Decode to raw observation space.
            g_obs_raw = self.obs_raw_autoencoder.decode(g_obs)

            # Encode the transformed raw obs to get features.
            if self.backbone is not None:
                g_obs_feature = self.backbone(g_obs_raw)
                batch_obs_features[f"obs_feature_{i}"] = g_obs_feature
            else:
                batch_obs_features[f"obs_raw_{i}"] = g_obs_raw

        return batch_obs_features

    def train(self, mode=True):
        """Set the module mode; the frozen submodules stay in evaluation mode.

        Args:
            mode: Whether to set training mode.
        """
        super().train(mode=mode)
        self.obs_raw_autoencoder.eval()
        self.obs_autoencoder.eval()
        self.action_autoencoder.eval()
        self.generator.eval()
        if self.backbone is not None:
            self.backbone.eval()


class ObsDiscoveredInverter(nn.Module):
    """Observation features of the round trip ``g^-1(g(x))`` for every group element."""

    def __init__(
        self,
        backbone: nn.Module,
        obs_raw_autoencoder: nn.Module,
        obs_autoencoder: nn.Module,
        action_autoencoder: nn.Module,
        generator: nn.Module,
        lie_dim: int,
        num_equiv_obs: int,
        device: torch.device,
        include_trivial_features: bool = False,
    ):
        """Initialize the ObsDiscoveredInverter.

        Args:
            backbone: Frozen image backbone, or ``None`` to return raw observations instead of features.
            obs_raw_autoencoder: Stage 1 raw-observation autoencoder.
            obs_autoencoder: Observation-feature autoencoder of the symmetry model.
            action_autoencoder: Action autoencoder of the symmetry model.
            generator: Cyclic group whose elements are enumerated.
            lie_dim: Dimension of each equivariant latent block.
            num_equiv_obs: Number of equivariant blocks in the observation latent.
            device: Torch device used for tensors and modules.
            include_trivial_features: Whether to also output element 0 (the identity).
        """
        super().__init__()

        self.device = device
        self.obs_raw_autoencoder = freeze_network(obs_raw_autoencoder).to(device)
        self.obs_autoencoder = freeze_network(obs_autoencoder).to(device)
        self.action_autoencoder = freeze_network(action_autoencoder).to(device)
        self.generator = freeze_network(generator).to(device)
        self.backbone = backbone

        if self.backbone is not None:
            self.backbone = freeze_network(backbone).to(device)
            self.backbone.eval()
        self.obs_raw_autoencoder.eval()
        self.obs_autoencoder.eval()
        self.action_autoencoder.eval()
        self.generator.eval()

        self.lie_dim = lie_dim
        self.num_equiv_obs = num_equiv_obs
        self.include_trivial_features = include_trivial_features

    def latent_group_transform(self, z, g_matrices, num_equiv):
        """Transform the equivariant part of ``z`` by ``g_matrices`` and keep the invariant part.

        Args:
            z: Latent batch of shape ``(B, D)``.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.
            num_equiv: Number of equivariant blocks of size ``lie_dim``.

        Returns:
            Transformed latent batch of shape ``(B, D)``.
        """
        batch_size = z.shape[0]
        idx = num_equiv * self.lie_dim
        z_equiv, z_invar = z[:, :idx], z[:, idx:]
        z_equiv = z[:, :idx].reshape(batch_size, num_equiv, self.lie_dim)

        if z_equiv.numel() > 0:
            g_z_equiv = self.generator(z_equiv, g_matrices)
            g_z_equiv = g_z_equiv.reshape(batch_size, num_equiv * self.lie_dim)
            g_z = torch.cat([g_z_equiv, z_invar], dim=-1)
        else:
            g_z = z_invar

        return g_z

    def group_transform(self, obs_raw, g_matrices):
        """Transform raw observations by ``g_matrices`` through the autoencoders.

        Args:
            obs_raw: Mapping from observation mode to raw observation batch.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.

        Returns:
            Mapping from observation mode to transformed raw observation batch.
        """
        obs, _ = self.obs_raw_autoencoder.encode(obs_raw)
        z_obs, _ = self.obs_autoencoder.encode(obs)
        g_z_obs = self.latent_group_transform(z_obs, g_matrices, self.num_equiv_obs)
        g_obs = self.obs_autoencoder.decode(g_z_obs)
        g_obs_raw = self.obs_raw_autoencoder.decode(g_obs)
        return g_obs_raw

    @torch.inference_mode()
    def forward(self, obs_raw: torch.Tensor):
        """Compute the observation features after the round trip ``g^-1(g(x))``.

        Args:
            obs_raw: Mapping from observation mode to raw observation batch.

        Returns:
            Dictionary with ``obs_feature`` (untransformed) and ``obs_feature_{i}``
            for each element ``i``. Without a backbone, the raw observations
            ``obs_raw`` and ``obs_raw_{i}`` instead.
        """
        obs_raw = to_tensor(obs_raw, device=self.device, dtype=torch.float32)
        if self.backbone is not None:
            obs_feature = self.backbone(obs_raw)
            batch_obs_features = {"obs_feature": obs_feature}
            B = obs_feature.shape[0]
            dtype = obs_feature.dtype
        else:
            batch_obs_features = {"obs_raw": obs_raw}
            first_value = next(iter(obs_raw.values()))
            B = first_value.shape[0]
            dtype = torch.float32

        order = self.generator.order
        start = 1
        if self.include_trivial_features:
            start = 0

        for idx in range(start, order):
            g_matrices = self.generator.get_g_matrices(
                batch_size=B, idx=idx, device=self.device, dtype=dtype
            )
            g_inv_matrices = self.generator.get_g_inverse(g_matrices)

            g_obs_raw = self.group_transform(obs_raw, g_matrices)
            g_inv_g_obs_raw = self.group_transform(g_obs_raw, g_inv_matrices)

            if self.backbone is not None:
                batch_obs_features[f"obs_feature_{idx}"] = self.backbone(g_inv_g_obs_raw)
            else:
                batch_obs_features[f"obs_raw_{idx}"] = g_inv_g_obs_raw

        return batch_obs_features

    def train(self, mode=True):
        """Set the module mode; the frozen submodules stay in evaluation mode.

        Args:
            mode: Whether to set training mode.
        """
        super().train(mode=mode)
        self.obs_raw_autoencoder.eval()
        self.obs_autoencoder.eval()
        self.action_autoencoder.eval()
        self.generator.eval()
        if self.backbone is not None:
            self.backbone.eval()


class ActionDiscoveredInverter(nn.Module):
    """Map the action ``action_{i}`` predicted in frame ``i`` back with the inverse of element ``i``.

    ``action`` is passed through unchanged.
    """

    def __init__(
        self,
        action_autoencoder,
        generator,
        num_equiv_action,
        lie_dim,
        include_trivial_features: bool = False,
    ):
        """Initialize the ActionDiscoveredInverter.

        Args:
            action_autoencoder: Action autoencoder of the symmetry model.
            generator: Cyclic group whose elements are enumerated.
            num_equiv_action: Number of equivariant blocks in the action latent.
            lie_dim: Dimension of each equivariant latent block.
            include_trivial_features: Whether to inverse-transform the
                numbered identity action ``act_0`` in addition to ``action``.
        """
        super().__init__()

        # Symmetry parameters.
        self.num_equiv_action = num_equiv_action
        self.lie_dim = lie_dim
        self.include_trivial_features = include_trivial_features

        # Pretrained networks.
        self.generator = freeze_network(generator)
        self.action_autoencoder = freeze_network(action_autoencoder)

    def latent_group_transform(self, z, g_matrices, num_equiv):
        """Transform the equivariant part of ``z`` by ``g_matrices`` and keep the invariant part.

        Args:
            z: Latent batch of shape ``(B, D)``.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.
            num_equiv: Number of equivariant blocks of size ``lie_dim``.

        Returns:
            Transformed latent batch of shape ``(B, D)``.
        """
        # Split the latent into equivariant and invariant parts.
        batch_size = z.shape[0]
        idx = num_equiv * self.lie_dim
        z_equiv, z_invar = z[:, :idx], z[:, idx:]
        z_equiv = z[:, :idx].reshape(batch_size, num_equiv, self.lie_dim)

        # Transform the equivariant latent with generator.
        if z_equiv.numel() > 0:
            g_z_equiv = self.generator(z_equiv, g_matrices)
            g_z_equiv = g_z_equiv.reshape(batch_size, num_equiv * self.lie_dim)
            g_z = torch.cat([g_z_equiv, z_invar], dim=-1)
        else:
            g_z = z_invar

        return g_z

    def transform_action(self, out, g_matrices):
        """Transform actions by ``g_matrices`` through the action autoencoder.

        Args:
            out: Action batch.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.

        Returns:
            Transformed action batch.
        """
        # Encode the action mean.
        z_out, _ = self.action_autoencoder.encode(out)

        # Transform the latent action mean with group g.
        g_z_out = self.latent_group_transform(
            z_out, g_matrices, self.num_equiv_action
        )

        # Decode to get transformed action mean.
        g_out = self.action_autoencoder.decode(g_z_out)
        return g_out

    def forward(self, batch):
        """Map the action predicted in each frame back with the inverse element.

        Args:
            batch: Dictionary with ``action`` and ``action_{i}`` for each element ``i``.

        Returns:
            Dictionary with ``action`` unchanged and ``action_{i}`` transformed by the
            inverse of element ``i``.
        """
        # Get batch size, dtype, device.
        B = batch['action'].shape[0]
        dtype = batch['action'].dtype
        device = batch['action'].device
        order = self.generator.order

        # Collect the actions of every group element.
        actions = {}
        actions["action"] = batch['action']

        start = 1
        if self.include_trivial_features:
            start = 0

        for idx in range(start, order):
            # Sample symmetry transformations.
            g_matrices = self.generator.get_g_matrices(
                batch_size=B, idx=idx, device=device, dtype=dtype
            )

            # Get the inverse group matrices.
            g_inv_matrices = self.generator.get_g_inverse(
                g_matrices
            )

            # Apply inverse transformation to the policy outputs.
            actions[f'action_{idx}'] = self.transform_action(
                batch[f'action_{idx}'], g_inv_matrices
            )

        return actions

    def train(self, mode=True):
        """Set the module mode; the frozen submodules stay in evaluation mode.

        Args:
            mode: Whether to set training mode.
        """
        super().train(mode=mode)
        self.generator.eval()
        self.action_autoencoder.eval()


class ActionDiscoveredConstructor(nn.Module):
    """Actions transformed by every group element."""

    def __init__(
        self,
        action_autoencoder,
        generator,
        num_equiv_action,
        lie_dim,
        device,
        include_trivial_features: bool = False
    ):
        """Initialize the ActionDiscoveredConstructor.

        Args:
            action_autoencoder: Action autoencoder of the symmetry model.
            generator: Cyclic group whose elements are enumerated.
            num_equiv_action: Number of equivariant blocks in the action latent.
            lie_dim: Dimension of each equivariant latent block.
            device: Torch device used for tensors and modules.
            include_trivial_features: Whether to also output element 0 (the identity).
        """
        super().__init__()

        # Symmetry parameters.
        self.num_equiv_action = num_equiv_action
        self.lie_dim = lie_dim
        self.include_trivial_features = include_trivial_features

        # Pretrained networks.
        self.device = device
        self.generator = freeze_network(generator).to(device)
        self.action_autoencoder = freeze_network(action_autoencoder).to(device)

    def latent_group_transform(self, z, g_matrices, num_equiv):
        """Transform the equivariant part of ``z`` by ``g_matrices`` and keep the invariant part.

        Args:
            z: Latent batch of shape ``(B, D)``.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.
            num_equiv: Number of equivariant blocks of size ``lie_dim``.

        Returns:
            Transformed latent batch of shape ``(B, D)``.
        """
        # Split the latent into equivariant and invariant parts.
        batch_size = z.shape[0]
        idx = num_equiv * self.lie_dim
        z_equiv, z_invar = z[:, :idx], z[:, idx:]
        z_equiv = z[:, :idx].reshape(batch_size, num_equiv, self.lie_dim)

        # Transform the equivariant latent with generator.
        if z_equiv.numel() > 0:
            g_z_equiv = self.generator(z_equiv, g_matrices)
            g_z_equiv = g_z_equiv.reshape(batch_size, num_equiv * self.lie_dim)
            g_z = torch.cat([g_z_equiv, z_invar], dim=-1)
        else:
            g_z = z_invar

        return g_z

    def transform_action(self, out, g_matrices):
        """Transform actions by ``g_matrices`` through the action autoencoder.

        Args:
            out: Action batch.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.

        Returns:
            Transformed action batch.
        """
        # Encode the action mean.
        z_out, _ = self.action_autoencoder.encode(out)

        # Transform the latent action mean with group g.
        g_z_out = self.latent_group_transform(
            z_out, g_matrices, self.num_equiv_action
        )

        # Decode to get transformed action mean.
        g_out = self.action_autoencoder.decode(g_z_out)
        return g_out

    def forward(self, action):
        """Transform an action batch by every group element.

        Args:
            action: Action batch.

        Returns:
            Dictionary with ``action`` (untransformed) and ``action_{i}``, the actions
            transformed by element ``i``.
        """
        # Get batch size, dtype, device.
        action = to_tensor(action, device=self.device, dtype=torch.float32)
        B = action.shape[0]
        dtype = action.dtype
        device = action.device
        order = self.generator.order

        # Collect the actions of every group element.
        all_actions = []
        all_g_matrices = []
        for idx in range(0, order):
            all_actions.append(action)
            # Sample symmetry transformations.
            g_matrices = self.generator.get_g_matrices(
                batch_size=B, idx=idx, device=device, dtype=dtype
            )
            all_g_matrices.append(g_matrices)

        all_actions = torch.cat(all_actions, dim=0)
        all_g_matrices = torch.cat(all_g_matrices, dim=0)
        all_transformed_actions = self.transform_action(
            all_actions, all_g_matrices
        )
        all_transformed_actions = torch.split(all_transformed_actions, B, dim=0)

        # Construct the output actions.
        actions = {}
        actions["action"] = action

        start = 1
        if self.include_trivial_features:
            start = 0

        for idx in range(start, order):
            actions[f'action_{idx}'] = all_transformed_actions[idx]

        return actions


class ObsDiscoveredCompatibilityExtractor(nn.Module):
    """Observation features of ``h(g(x))`` and ``(hg)x`` for every pair of group elements.

    Used by the composition metric of ``mirror.eval_symmetry --compatibility``.
    """

    def __init__(
        self,
        backbone: nn.Module,
        obs_raw_autoencoder: nn.Module,
        obs_autoencoder: nn.Module,
        action_autoencoder: nn.Module,
        generator: nn.Module,
        lie_dim: int,
        num_equiv_obs: int,
        device: torch.device,
        include_trivial_features: bool = False,
    ):
        """Initialize the ObsDiscoveredCompatibilityExtractor.

        Args:
            backbone: Frozen image backbone, or ``None`` to return raw observations instead of features.
            obs_raw_autoencoder: Stage 1 raw-observation autoencoder.
            obs_autoencoder: Observation-feature autoencoder of the symmetry model.
            action_autoencoder: Action autoencoder of the symmetry model.
            generator: Cyclic group whose elements are enumerated.
            lie_dim: Dimension of each equivariant latent block.
            num_equiv_obs: Number of equivariant blocks in the observation latent.
            device: Torch device used for tensors and modules.
            include_trivial_features: Whether to also output element 0 (the identity).
        """
        super().__init__()

        # Store the device and the networks.
        self.device = device
        self.obs_raw_autoencoder = freeze_network(obs_raw_autoencoder).to(device)
        self.obs_autoencoder = freeze_network(obs_autoencoder).to(device)
        self.action_autoencoder = freeze_network(action_autoencoder).to(device)
        self.generator = freeze_network(generator).to(device)
        self.backbone = backbone

        # Ensure eval mode.
        if self.backbone is not None:
            self.backbone = freeze_network(backbone).to(device)
            self.backbone.eval()
        self.obs_raw_autoencoder.eval()
        self.obs_autoencoder.eval()
        self.action_autoencoder.eval()
        self.generator.eval()

        # Symmetry parameters.
        self.lie_dim = lie_dim
        self.num_equiv_obs = num_equiv_obs
        self.include_trivial_features = include_trivial_features

    def latent_group_transform(self, z, g_matrices, num_equiv):
        """Transform the equivariant part of ``z`` by ``g_matrices`` and keep the invariant part.

        Args:
            z: Latent batch of shape ``(B, D)``.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.
            num_equiv: Number of equivariant blocks of size ``lie_dim``.

        Returns:
            Transformed latent batch of shape ``(B, D)``.
        """
        # Split the latent into equivariant and invariant parts.
        batch_size = z.shape[0]
        idx = num_equiv * self.lie_dim
        z_equiv, z_invar = z[:, :idx], z[:, idx:]
        z_equiv = z[:, :idx].reshape(batch_size, num_equiv, self.lie_dim)

        # Transform the equivariant latent with generator.
        if z_equiv.numel() > 0:
            g_z_equiv = self.generator(z_equiv, g_matrices)
            g_z_equiv = g_z_equiv.reshape(batch_size, num_equiv * self.lie_dim)
            g_z = torch.cat([g_z_equiv, z_invar], dim=-1)
        else:
            g_z = z_invar

        return g_z

    def group_transform(self, obs_raw, g_matrices):
        """Transform raw observations by ``g_matrices`` through the autoencoders.

        Args:
            obs_raw: Mapping from observation mode to raw observation batch.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.

        Returns:
            Mapping from observation mode to transformed raw observation batch.
        """
        obs, _ = self.obs_raw_autoencoder.encode(obs_raw)
        z_obs, _ = self.obs_autoencoder.encode(obs)
        g_z_obs = self.latent_group_transform(
            z_obs, g_matrices, self.num_equiv_obs
        )
        g_obs = self.obs_autoencoder.decode(g_z_obs)
        g_obs_raw = self.obs_raw_autoencoder.decode(g_obs)
        return g_obs_raw

    @torch.inference_mode()
    def forward(self, obs_raw: torch.Tensor):
        """Compute the observation features of ``h(g(x))`` and ``(hg)x``.

        Requires a backbone.

        Args:
            obs_raw: Mapping from observation mode to raw observation batch.

        Returns:
            Two dictionaries, for ``h(g(x))`` and for ``(hg)x``. Each has
            ``obs_feature`` (untransformed) and ``obs_feature_{i}_{j}`` for
            ``g`` = element ``i`` and ``h`` = element ``j``.
        """
        # Encode the raw observations with the backbone.
        obs_raw = to_tensor(obs_raw, device=self.device, dtype=torch.float32)
        obs_feature = self.backbone(obs_raw)
        batch_hg_obs_features = {}
        batch_h_g_obs_features = {}
        batch_hg_obs_features[f"obs_feature"] = obs_feature.clone()
        batch_h_g_obs_features[f"obs_feature"] = obs_feature.clone()

        # Get batch size.
        B = obs_feature.shape[0]
        dtype = obs_feature.dtype
        order = self.generator.order

        start = 1
        if self.include_trivial_features:
            start = 0

        for i in range(start, order):
            for j in range(start, order):

                # Sample g and h symmetry transformations.
                g_matrices = self.generator.get_g_matrices(
                    batch_size=B, idx=i, device=self.device, dtype=dtype
                )

                h_matrices = self.generator.get_g_matrices(
                    batch_size=B, idx=j, device=self.device, dtype=dtype
                )

                # Get the hg matrices.
                hg_matrices = torch.bmm(g_matrices, h_matrices)

                # Transform with the product hg.
                hg_obs_raw = self.group_transform(obs_raw, hg_matrices)

                # Transform with g, then with h.
                g_obs_raw = self.group_transform(obs_raw, g_matrices)
                h_g_obs_raw = self.group_transform(g_obs_raw, h_matrices)

                # Store the features.
                batch_h_g_obs_features[f"obs_feature_{i}_{j}"] = self.backbone(h_g_obs_raw)
                batch_hg_obs_features[f"obs_feature_{i}_{j}"] = self.backbone(hg_obs_raw)

        return batch_h_g_obs_features, batch_hg_obs_features

    def train(self, mode=True):
        """Set the module mode; the frozen submodules stay in evaluation mode.

        Args:
            mode: Whether to set training mode.
        """
        super().train(mode=mode)
        self.obs_raw_autoencoder.eval()
        self.obs_autoencoder.eval()
        self.action_autoencoder.eval()
        self.generator.eval()
        if self.backbone is not None:
            self.backbone.eval()


class ActionDiscoveredCompatibilityConstructor(nn.Module):
    """Actions transformed by ``h(g(a))`` and ``(hg)a`` for every pair of group elements."""

    def __init__(
        self,
        action_autoencoder,
        generator,
        num_equiv_action,
        lie_dim,
        device,
        include_trivial_features: bool = False
    ):
        """Initialize the ActionDiscoveredCompatibilityConstructor.

        Args:
            action_autoencoder: Action autoencoder of the symmetry model.
            generator: Cyclic group whose elements are enumerated.
            num_equiv_action: Number of equivariant blocks in the action latent.
            lie_dim: Dimension of each equivariant latent block.
            device: Torch device used for tensors and modules.
            include_trivial_features: Whether to also output element 0 (the identity).
        """
        super().__init__()

        # Symmetry parameters.
        self.num_equiv_action = num_equiv_action
        self.lie_dim = lie_dim
        self.include_trivial_features = include_trivial_features

        # Pretrained networks.
        self.device = device
        self.generator = freeze_network(generator).to(device)
        self.action_autoencoder = freeze_network(action_autoencoder).to(device)

    def latent_group_transform(self, z, g_matrices, num_equiv):
        """Transform the equivariant part of ``z`` by ``g_matrices`` and keep the invariant part.

        Args:
            z: Latent batch of shape ``(B, D)``.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.
            num_equiv: Number of equivariant blocks of size ``lie_dim``.

        Returns:
            Transformed latent batch of shape ``(B, D)``.
        """
        # Split the latent into equivariant and invariant parts.
        batch_size = z.shape[0]
        idx = num_equiv * self.lie_dim
        z_equiv, z_invar = z[:, :idx], z[:, idx:]
        z_equiv = z[:, :idx].reshape(batch_size, num_equiv, self.lie_dim)

        # Transform the equivariant latent with generator.
        if z_equiv.numel() > 0:
            g_z_equiv = self.generator(z_equiv, g_matrices)
            g_z_equiv = g_z_equiv.reshape(batch_size, num_equiv * self.lie_dim)
            g_z = torch.cat([g_z_equiv, z_invar], dim=-1)
        else:
            g_z = z_invar

        return g_z

    def group_transform(self, out, g_matrices):
        """Transform actions by ``g_matrices`` through the action autoencoder.

        Args:
            out: Action batch.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.

        Returns:
            Transformed action batch.
        """
        # Encode the action mean.
        z_out, _ = self.action_autoencoder.encode(out)

        # Transform the latent action mean with group g.
        g_z_out = self.latent_group_transform(
            z_out, g_matrices, self.num_equiv_action
        )

        # Decode to get transformed action mean.
        g_out = self.action_autoencoder.decode(g_z_out)
        return g_out

    def forward(self, action):
        """Transform an action batch by ``h(g(a))`` and ``(hg)a``.

        Args:
            action: Action batch.

        Returns:
            Two dictionaries, for ``h(g(a))`` and for ``(hg)a``. Each has ``action``
            (untransformed) and ``action_{i}_{j}`` for ``g`` = element ``i`` and
            ``h`` = element ``j``.
        """
        # Get batch size, dtype, device.
        action = to_tensor(action, device=self.device, dtype=torch.float32)
        B = action.shape[0]
        dtype = action.dtype
        device = action.device
        order = self.generator.order

        # Collect the actions of every group element.
        batch_hg_action = {}
        batch_h_g_action = {}
        batch_hg_action[f"action"] = action.clone()
        batch_h_g_action[f"action"] = action.clone()

        start = 1
        if self.include_trivial_features:
            start = 0

        for i in range(start, order):
            for j in range(start, order):

                # Sample g and h symmetry transformations.
                g_matrices = self.generator.get_g_matrices(
                    batch_size=B, idx=i, device=self.device, dtype=dtype
                )

                h_matrices = self.generator.get_g_matrices(
                    batch_size=B, idx=j, device=self.device, dtype=dtype
                )

                # Get the hg matrices.
                hg_matrices = torch.bmm(g_matrices, h_matrices)

                # Transform with the product hg.
                hg_action = self.group_transform(action, hg_matrices)

                # Transform with g, then with h.
                g_action = self.group_transform(action, g_matrices)
                h_g_action = self.group_transform(g_action, h_matrices)

                # Store the transformed actions.
                batch_h_g_action[f"action_{i}_{j}"] = h_g_action
                batch_hg_action[f"action_{i}_{j}"] = hg_action

        return batch_h_g_action, batch_hg_action
