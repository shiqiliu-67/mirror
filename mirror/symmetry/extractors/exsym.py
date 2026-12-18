"""Apply the hand-designed (exsym) symmetry: rotations of the image and of the planar action.

Element ``i`` of the cyclic group C_n rotates images about their center by
``theta = 360 * i / n`` degrees, counterclockwise on screen, and rotates the
first two action components (the planar translation) by the same angle,
counterclockwise in the action's axes; the other action components are
unchanged. In the robosuite tasks this pairing matches the data: turning the
scene by ``+theta`` about the vertical axis turns the camera image like
``GridRotate(+theta)`` and the scripted controller's planar action by ``+theta``.

The group's ``forward(x, g)`` right-multiplies row vectors (``x @ g``), which
rotates ``x`` by ``-theta`` for the matrix ``g`` of angle ``theta``. Element
``i`` therefore acts on actions as ``forward(a, g_i^-1)``, and its inverse is
``forward(a, g_i)``. Outputs use the same keys as
:mod:`mirror.symmetry.extractors.discovered`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mirror.utils.tensor import to_tensor
from mirror.networks.utils import freeze_network


class GridRotate:
    """Rotate image batches about their center by a fixed angle with ``grid_sample``."""

    def __init__(self, angle_deg: float, mode="bilinear", padding_mode="border", align_corners=False):
        """Initialize the GridRotate.

        Args:
            angle_deg: Rotation angle in degrees.
            mode: ``grid_sample`` interpolation mode.
            padding_mode: ``grid_sample`` padding mode.
            align_corners: ``grid_sample`` ``align_corners`` flag.
        """
        self.angle_deg = angle_deg
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners
        self._cache = {}  # key: (H, W, device, dtype) -> (1,H,W,2)

    def _grid(self, H, W, device, dtype):
        """Return the cached sampling grid for images of size ``H x W``.

        Args:
            H: Image height.
            W: Image width.
            device: Torch device of the grid.
            dtype: Data type of the grid.

        Returns:
            Grid of shape ``(1, H, W, 2)``.
        """
        key = (H, W, device, dtype)
        if key in self._cache:
            return self._cache[key]

        angle = torch.deg2rad(torch.tensor(self.angle_deg, device=device, dtype=dtype))
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)

        A = torch.tensor([[cos_a, -sin_a, 0.0],
                          [sin_a,  cos_a, 0.0]], device=device, dtype=dtype).unsqueeze(0)  # (1,2,3)

        grid = F.affine_grid(A, size=(1, 1, H, W), align_corners=self.align_corners)  # (1,H,W,2)
        self._cache[key] = grid
        return grid

    def __call__(self, images: torch.Tensor):
        """Rotate an image batch.

        Args:
            images: Image batch of shape ``(N, C, H, W)``.

        Returns:
            Rotated image batch of the same shape.
        """
        N, C, H, W = images.shape
        grid1 = self._grid(H, W, images.device, images.dtype)
        grid = grid1.expand(N, -1, -1, -1)  # (N,H,W,2)
        return F.grid_sample(images, grid, mode=self.mode,
                             padding_mode=self.padding_mode, align_corners=self.align_corners)


class ObsExSymExtractor(nn.Module):
    """Observation features of the rotated images for every group element."""

    def __init__(
        self,
        backbone: nn.Module,
        generator: nn.Module,
        device: torch.device,
        include_trivial_features: bool = False
    ):
        """Initialize the ObsExSymExtractor.

        Args:
            backbone: Frozen image backbone, or ``None`` to return raw observations instead of features.
            generator: Cyclic group whose elements are enumerated.
            device: Torch device used for tensors and modules.
            include_trivial_features: Whether to also output element 0 (the identity).
        """
        super().__init__()

        # Store the device and the networks.
        self.device = device
        self.generator = freeze_network(generator).to(device)
        self.backbone = backbone
        self.include_trivial_features = include_trivial_features

        # Ensure eval mode.
        self.generator.eval()
        if self.backbone is not None:
            self.backbone = freeze_network(backbone).to(device)
            self.backbone.eval()

        # Only cyclic groups are supported.
        assert self.generator.group_type == "cyclic"

        # Build image rotation modules.
        self.rotator = {}
        start = 1
        if self.include_trivial_features:
            start = 0

        for i in range(start, self.generator.order):
            angle_deg = (360.0 / self.generator.order) * i
            self.rotator[i] = GridRotate(angle_deg=angle_deg)

    @torch.inference_mode()
    def forward(self, obs_raw: torch.Tensor):
        """Compute the observation features of the rotated images.

        Args:
            obs_raw: Mapping from observation mode to raw observation batch.

        Returns:
            Dictionary with ``obs_feature`` (unrotated) and ``obs_feature_{i}`` for
            each element ``i``. Without a backbone, the raw observations
            ``obs_raw`` and ``obs_raw_{i}`` instead.
        """
        # Encode the raw observations with the backbone.
        obs_raw = to_tensor(obs_raw, device=self.device, dtype=torch.float32)
        if self.backbone is not None:
            obs_feature = self.backbone(obs_raw)
            batch_obs_features = {"obs_feature": obs_feature}
        else:
            batch_obs_features = {"obs_raw": obs_raw}

        # Rotate the raw observations by every group element.
        order = self.generator.order
        start = 1
        if self.include_trivial_features:
            start = 0
        for i in range(start, order):
            # Rotate the raw observations.
            rotator = self.rotator[i]
            g_obs_raw = {}
            for key, value in obs_raw.items():
                g_obs_raw[key] = torch.clamp(rotator(value), 0.0, 255.0)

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
        self.generator.eval()
        if self.backbone is not None:
            self.backbone.eval()


class ObsExSymInverter(nn.Module):
    """Observation features of the round trip ``g^-1(g(x))`` (rotate, then rotate back)."""

    def __init__(
        self,
        backbone: nn.Module,
        generator: nn.Module,
        device: torch.device,
        include_trivial_features: bool = False,
    ):
        """Initialize the ObsExSymInverter.

        Args:
            backbone: Frozen image backbone, or ``None`` to return raw observations instead of features.
            generator: Cyclic group whose elements are enumerated.
            device: Torch device used for tensors and modules.
            include_trivial_features: Whether to also output element 0 (the identity).
        """
        super().__init__()

        self.device = device
        self.generator = freeze_network(generator).to(device)
        self.backbone = backbone
        self.include_trivial_features = include_trivial_features

        self.generator.eval()
        if self.backbone is not None:
            self.backbone = freeze_network(backbone).to(device)
            self.backbone.eval()

        assert self.generator.group_type == "cyclic"

        self.rotator = {}
        start = 1
        if self.include_trivial_features:
            start = 0

        for i in range(start, self.generator.order):
            angle_deg = (360.0 / self.generator.order) * i
            self.rotator[i] = GridRotate(angle_deg=angle_deg)

    def group_transform(self, obs_raw, idx: int):
        """Rotate raw observations by one group element.

        Args:
            obs_raw: Mapping from observation mode to raw observation batch.
            idx: Index of the group element.

        Returns:
            Mapping from observation mode to rotated observation batch, clamped
            to ``[0, 255]``.
        """
        rotator = self.rotator[idx]
        g_obs_raw = {}
        for key, value in obs_raw.items():
            g_obs_raw[key] = torch.clamp(rotator(value), 0.0, 255.0)
        return g_obs_raw

    @torch.inference_mode()
    def forward(self, obs_raw: torch.Tensor):
        """Compute the observation features after rotating and rotating back.

        Args:
            obs_raw: Mapping from observation mode to raw observation batch.

        Returns:
            Dictionary with ``obs_feature`` (unrotated) and ``obs_feature_{i}`` for
            each element ``i``. Without a backbone, the raw observations
            ``obs_raw`` and ``obs_raw_{i}`` instead.
        """
        obs_raw = to_tensor(obs_raw, device=self.device, dtype=torch.float32)
        if self.backbone is not None:
            obs_feature = self.backbone(obs_raw)
            batch_obs_features = {"obs_feature": obs_feature}
        else:
            batch_obs_features = {"obs_raw": obs_raw}

        order = self.generator.order
        start = 1
        if self.include_trivial_features:
            start = 0

        for idx in range(start, order):
            g_obs_raw = self.group_transform(obs_raw, idx)
            g_inv_idx = (-idx) % order
            g_inv_g_obs_raw = self.group_transform(g_obs_raw, g_inv_idx)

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
        self.generator.eval()
        if self.backbone is not None:
            self.backbone.eval()


class ActionExSymInverter(nn.Module):
    """Map the action ``action_{i}`` predicted in frame ``i`` back with the inverse of element ``i``.

    The inverse of element ``i`` rotates the planar action by ``-theta_i``; it
    undoes :class:`ActionExSymConstructor`.
    """

    def __init__(
        self,
        generator,
        include_trivial_features: bool = False,
    ):
        """Initialize the ActionExSymInverter.

        Args:
            generator: Cyclic group whose elements are enumerated.
            include_trivial_features: Whether to inverse-transform the
                numbered identity action ``action_0`` in addition to ``action``.
        """
        super().__init__()
        self.generator = freeze_network(generator)
        self.include_trivial_features = include_trivial_features
        assert generator.group_type == "cyclic"

    def transform_action(self, action, g_matrices):
        """Apply ``forward(., g_matrices)`` to the first two action components.

        Args:
            action: Action batch.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.

        Returns:
            Transformed action batch.
        """
        batch_size = action.shape[0]
        action_equiv = action[:, :2].reshape(batch_size, 1, 2)
        action_invar = action[..., 2:]

        # Rotate the planar part of the action.
        g_action_equiv = self.generator(action_equiv, g_matrices).reshape(batch_size, 2)
        g_out = torch.cat([g_action_equiv, action_invar], dim=-1)

        return g_out

    def forward(self, batch):
        """Map the action predicted in each frame back with the inverse element.

        Args:
            batch: Dictionary with ``action`` and ``action_{i}`` for each element ``i``.

        Returns:
            Dictionary with ``action`` unchanged and ``action_{i}`` transformed by
            the inverse of element ``i`` (planar part rotated by ``-theta_i``).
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
            # Element idx acts on actions as forward(., g^-1) (see
            # ActionExSymConstructor), so its inverse is forward(., g).
            g_matrices = self.generator.get_g_matrices(
                batch_size=B, idx=idx, device=device, dtype=dtype
            )

            # Map the policy output of frame idx back to the original frame.
            actions[f'action_{idx}'] = self.transform_action(
                batch[f'action_{idx}'], g_matrices
            )

        return actions

    def train(self, mode=True):
        """Set the module mode; the frozen submodules stay in evaluation mode.

        Args:
            mode: Whether to set training mode.
        """
        super().train(mode=mode)
        self.generator.eval()


class ActionExSymConstructor(nn.Module):
    """Actions rotated for every group element, aligned with the rotated observations."""

    def __init__(
        self,
        generator,
        device: torch.device,
        include_trivial_features=False,
    ):
        """Initialize the ActionExSymConstructor.

        Args:
            generator: Cyclic group whose elements are enumerated.
            device: Torch device used for tensors and modules.
            include_trivial_features: Whether to also output element 0 (the identity).
        """
        super().__init__()
        self.generator = freeze_network(generator)
        self.device = device
        self.generator.to(device)
        self.include_trivial_features = include_trivial_features
        assert generator.group_type == "cyclic"

    def transform_action(self, action, g_matrices):
        """Rotate the first two action components by the angles of ``g_matrices``.

        ``forward`` right-multiplies row vectors, so ``forward(., g^-1)`` rotates
        the action by ``+theta``, in the same direction as the image.

        Args:
            action: Action batch.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.

        Returns:
            Transformed action batch.
        """
        batch_size = action.shape[0]
        action_equiv = action[:, :2].reshape(batch_size, 1, 2)
        action_invar = action[..., 2:]

        # forward(., g^-1) rotates by +theta, matching the image rotation.
        g_matrices = self.generator.get_g_inverse(g_matrices)

        # Rotate the planar part of the action.
        g_action_equiv = self.generator(action_equiv, g_matrices).reshape(batch_size, 2)
        g_out = torch.cat([g_action_equiv, action_invar], dim=-1)

        return g_out

    def forward(self, action):
        """Transform an action batch by every group element.

        Args:
            action: Action batch.

        Returns:
            Dictionary with ``action`` (untransformed) and ``action_{i}``, the actions
            transformed for element ``i``.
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
        start = 1
        if self.include_trivial_features:
            start = 0

        for idx in range(start, order):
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
        for idx in range(0, order):
            actions[f'action_{idx}'] = all_transformed_actions[idx]
        return actions

    def train(self, mode=True):
        """Set the module mode; the frozen submodules stay in evaluation mode.

        Args:
            mode: Whether to set training mode.
        """
        super().train(mode=mode)
        self.generator.eval()


class ObsExSymCompatibilityExtractor(nn.Module):
    """Observation features of ``h(g(x))`` and ``(hg)x`` for every pair of group elements."""

    def __init__(
        self,
        backbone: nn.Module,
        generator: nn.Module,
        device: torch.device,
        include_trivial_features: bool = False
    ):
        """Initialize the ObsExSymCompatibilityExtractor.

        Args:
            backbone: Frozen image backbone, or ``None`` to return raw observations instead of features.
            generator: Cyclic group whose elements are enumerated.
            device: Torch device used for tensors and modules.
            include_trivial_features: Whether to also output element 0 (the identity).
        """
        super().__init__()

        # Store the device and the networks.
        self.device = device
        self.generator = freeze_network(generator).to(device)
        self.backbone = backbone
        self.include_trivial_features = include_trivial_features

        # Ensure eval mode.
        self.generator.eval()
        if self.backbone is not None:
            self.backbone = freeze_network(backbone).to(device)
            self.backbone.eval()

        # Only cyclic groups are supported.
        assert self.generator.group_type == "cyclic"

        # Build image rotation modules.
        self.rotator = {}
        start = 1
        if self.include_trivial_features:
            start = 0

        for i in range(start, self.generator.order):
            angle_deg = (360.0 / self.generator.order) * i
            self.rotator[i] = GridRotate(angle_deg=angle_deg)

    def group_transform(self, obs_raw, idx: int):
        """Rotate raw observations by one group element.

        Args:
            obs_raw: Mapping from observation mode to raw observation batch.
            idx: Index of the group element.

        Returns:
            Mapping from observation mode to rotated observation batch, clamped
            to ``[0, 255]``.
        """
        # Rotate the raw observations.
        rotator = self.rotator[idx]
        g_obs_raw = {}
        for key, value in obs_raw.items():
            g_obs_raw[key] = torch.clamp(rotator(value), 0.0, 255.0)
        return g_obs_raw

    @torch.inference_mode()
    def forward(self, obs_raw: torch.Tensor):
        """Compute the observation features of ``h(g(x))`` and ``(hg)x``.

        Requires a backbone.

        Args:
            obs_raw: Mapping from observation mode to raw observation batch.

        Returns:
            Two dictionaries, for ``h(g(x))`` and for ``(hg)x``. Each has
            ``obs_feature`` (unrotated) and ``obs_feature_{i}_{j}`` for ``g`` =
            element ``i`` and ``h`` = element ``j``.
        """
        # Encode the raw observations with the backbone.
        obs_raw = to_tensor(obs_raw, device=self.device, dtype=torch.float32)
        obs_feature = self.backbone(obs_raw)
        batch_hg_obs_features = {}
        batch_h_g_obs_features = {}
        batch_hg_obs_features["obs_feature"] = obs_feature.clone()
        batch_h_g_obs_features["obs_feature"] = obs_feature.clone()

        # Rotate the raw observations by every group element.
        order = self.generator.order
        start = 1
        if self.include_trivial_features:
            start = 0

        for i in range(start, order):
            for j in range(start, order):
                # Sample g and h symmetry transformations.
                g_idx = i
                h_idx = j
                hg_idx = (i + j) % order

                # Transform with the product hg.
                hg_obs_raw = self.group_transform(obs_raw, hg_idx)

                # Transform with g, then with h.
                g_obs_raw = self.group_transform(obs_raw, g_idx)
                h_g_obs_raw = self.group_transform(g_obs_raw, h_idx)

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
        self.generator.eval()
        if self.backbone is not None:
            self.backbone.eval()


class ActionExSymCompatibilityConstructor(nn.Module):
    """Actions transformed by ``h(g(a))`` and ``(hg)a`` for every pair of group elements."""

    def __init__(
        self,
        generator,
        device: torch.device,
        include_trivial_features=False,
    ):
        """Initialize the ActionExSymCompatibilityConstructor.

        Args:
            generator: Cyclic group whose elements are enumerated.
            device: Torch device used for tensors and modules.
            include_trivial_features: Whether to also output element 0 (the identity).
        """
        super().__init__()
        self.generator = freeze_network(generator)
        self.device = device
        self.generator.to(device)
        self.include_trivial_features = include_trivial_features
        assert generator.group_type == "cyclic"

    def group_transform(self, action, g_matrices):
        """Rotate the first two action components by the angles of ``g_matrices``.

        ``forward`` right-multiplies row vectors, so ``forward(., g^-1)`` rotates
        the action by ``+theta``, in the same direction as the image.

        Args:
            action: Action batch.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.

        Returns:
            Transformed action batch.
        """
        batch_size = action.shape[0]
        action_equiv = action[:, :2].reshape(batch_size, 1, 2)
        action_invar = action[..., 2:]

        # forward(., g^-1) rotates by +theta, matching the image rotation.
        g_matrices = self.generator.get_g_inverse(g_matrices)

        # Rotate the planar part of the action.
        g_action_equiv = self.generator(action_equiv, g_matrices).reshape(batch_size, 2)
        g_out = torch.cat([g_action_equiv, action_invar], dim=-1)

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

    def train(self, mode=True):
        """Set the module mode; the frozen submodules stay in evaluation mode.

        Args:
            mode: Whether to set training mode.
        """
        super().train(mode=mode)
        self.generator.eval()
