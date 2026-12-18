"""Building blocks for the autoencoders and discriminators.

Normalization layers that accept extra leading batch dimensions, MLP and CNN blocks,
weight-initialization helpers and the ``Normalizer`` module.
"""

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import orthogonal, spectral_norm

from mirror.networks.utils import denormalize_tensor, normalize_tensor


def _maybe_spectral_norm(layer, enabled: bool):
    """Wrap ``layer`` with spectral normalization if ``enabled``."""
    return spectral_norm(layer) if enabled else layer


class BatchNorm1d(nn.Module):
    """Batch normalization over the last axis of inputs with any number of leading dimensions."""

    def __init__(self, hidden_dim, is_last=False, affine=True):
        """Initialize the layer.

        Args:
            hidden_dim: Number of features.
            is_last: Whether the layer is the last normalization of a residual
                branch. ``init_residual_net`` then initializes its scale to
                zero.
            affine: Whether the layer has learnable affine parameters.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.is_last = is_last
        self.affine = affine
        self.bn = nn.BatchNorm1d(hidden_dim, affine=affine)

    def forward(self, x):
        """Normalize ``x`` of shape ``[..., hidden_dim]`` over its last axis."""
        last_dim = x.shape[-1]
        assert last_dim == self.hidden_dim, (
            f"D: {last_dim}, hidden_dim: {self.hidden_dim}, x.shape: {x.shape}"
        )
        # Support tensors with extra leading batch dimensions by normalizing only
        # along the final feature axis.
        return self.bn(x.reshape(-1, last_dim)).reshape(x.shape)


class Flatten2d(nn.Module):
    """Flatten the trailing ``[C, H, W]`` axes and keep any leading batch dimensions."""

    def __init__(self):
        """Initialize the layer."""
        super().__init__()
        self.flatten = nn.Flatten()

    def forward(self, x):
        """Flatten ``x`` of shape ``[..., C, H, W]`` to ``[..., C * H * W]``."""
        *batch_dims, channels, height, width = x.shape
        x_flat = self.flatten(x.reshape(-1, channels, height, width))
        return x_flat.reshape(*batch_dims, -1)


class BatchNorm2d(nn.Module):
    """Batch normalization for inputs shaped ``[..., C, H, W]``."""

    def __init__(self, num_features: int, is_last=False, affine=True):
        """Initialize the layer.

        Args:
            num_features: Number of channels.
            is_last: Whether the layer is the last normalization of a residual
                branch. ``init_residual_net`` then initializes its scale to
                zero.
            affine: Whether the layer has learnable affine parameters.
        """
        super().__init__()
        self.is_last = is_last
        self.affine = affine
        self.bn = nn.BatchNorm2d(num_features, affine=affine)

    def forward(self, x):
        """Normalize ``x`` of shape ``[..., C, H, W]``."""
        *batch_dims, channels, height, width = x.shape
        # Flatten leading batch dimensions so the wrapped PyTorch norm sees a
        # standard [N, C, H, W] tensor.
        x_flat = x.reshape(-1, channels, height, width)
        y_flat = self.bn(x_flat)
        return y_flat.reshape(*batch_dims, channels, height, width)


class InstanceNorm2d(nn.Module):
    """Instance normalization for inputs shaped ``[..., C, H, W]``."""

    def __init__(self, num_features: int, is_last=False, affine=True):
        """Initialize the layer.

        Args:
            num_features: Number of channels.
            is_last: Whether the layer is the last normalization of a residual
                branch. Stored only.
            affine: Whether the layer has learnable affine parameters.
        """
        super().__init__()
        self.is_last = is_last
        self.affine = affine
        self.norm = nn.InstanceNorm2d(num_features, affine=affine)

    def forward(self, x):
        """Normalize ``x`` of shape ``[..., C, H, W]``."""
        *batch_dims, channels, height, width = x.shape
        x_flat = x.reshape(-1, channels, height, width)
        y_flat = self.norm(x_flat)
        return y_flat.reshape(*batch_dims, channels, height, width)


class GroupNorm2d(nn.Module):
    """Group normalization with ``hidden_dim // 4`` groups for inputs shaped ``[..., C, H, W]``."""

    def __init__(self, hidden_dim: int, is_last=False, affine=True):
        """Initialize the layer.

        Args:
            hidden_dim: Number of channels.
            is_last: Stored only.
            affine: Stored only; the wrapped ``GroupNorm`` is always affine.
        """
        super().__init__()
        self.is_last = is_last
        self.affine = affine
        self.norm = nn.GroupNorm(num_groups=hidden_dim // 4, num_channels=hidden_dim)

    def forward(self, x):
        """Normalize ``x`` of shape ``[..., C, H, W]``."""
        *batch_dims, channels, height, width = x.shape
        x_flat = x.reshape(-1, channels, height, width)
        y_flat = self.norm(x_flat)
        return y_flat.reshape(*batch_dims, channels, height, width)


class LayerNorm2d(nn.Module):
    """Layer normalization over ``[C, H, W]`` (one-group ``GroupNorm``) for inputs shaped ``[..., C, H, W]``."""

    def __init__(self, hidden_dim: int, is_last=False, affine=True):
        """Initialize the layer.

        Args:
            hidden_dim: Number of channels.
            is_last: Stored only.
            affine: Stored only; the wrapped ``GroupNorm`` is always affine.
        """
        super().__init__()
        self.is_last = is_last
        self.affine = affine
        self.norm = nn.GroupNorm(num_groups=1, num_channels=hidden_dim)

    def forward(self, x):
        """Normalize ``x`` of shape ``[..., C, H, W]``."""
        *batch_dims, channels, height, width = x.shape
        x_flat = x.reshape(-1, channels, height, width)
        y_flat = self.norm(x_flat)
        return y_flat.reshape(*batch_dims, channels, height, width)


class LayerNorm1d(nn.Module):
    """Layer normalization over the last axis of inputs with any number of leading dimensions."""

    def __init__(self, hidden_dim, is_last=False, affine=True):
        """Initialize the layer.

        Args:
            hidden_dim: Number of features.
            is_last: Stored only.
            affine: Whether the layer has learnable affine parameters.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.is_last = is_last
        self.affine = affine
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=affine)

    def forward(self, x):
        """Normalize ``x`` of shape ``[..., hidden_dim]`` over its last axis."""
        last_dim = x.shape[-1]
        assert last_dim == self.hidden_dim, (
            f"D: {last_dim}, hidden_dim: {self.hidden_dim}, x.shape: {x.shape}"
        )
        return self.norm(x.reshape(-1, last_dim)).reshape(x.shape)


def get_activation_param(activation):
    """Return the initialization name and parameter of an activation module.

    Args:
        activation: Activation module instance.

    Returns:
        ``(name, param)``, where ``param`` is the negative slope for
        ``LeakyReLU``, ``alpha`` for ``ELU`` and ``None`` otherwise.

    Raises:
        ValueError: If the activation is not supported.
    """
    if isinstance(activation, nn.LeakyReLU):
        return "leaky_relu", activation.negative_slope
    if isinstance(activation, nn.ELU):
        return "elu", activation.alpha
    if isinstance(activation, nn.SELU):
        return "selu", None
    if isinstance(activation, nn.GELU):
        return "gelu", None
    if isinstance(activation, nn.SiLU):
        return "silu", None
    if isinstance(activation, nn.ReLU):
        return "relu", None
    if isinstance(activation, nn.Tanh):
        return "tanh", None
    if isinstance(activation, nn.Sigmoid):
        return "sigmoid", None

    raise ValueError(f"Activation {activation} is not supported for weight initialization.")


@torch.no_grad()
def init_residual_net(activation: nn.Module):
    """Return an initializer matched to the chosen activation."""
    name, slope = get_activation_param(activation)

    def _init(module):
        """Initialize one module in place."""
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            if name == "selu":
                nn.init.lecun_normal_(module.weight)
            elif name == "leaky_relu":
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="leaky_relu",
                    a=slope,
                )
            elif name in {"relu", "gelu", "silu", "elu"}:
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            else:
                nn.init.xavier_normal_(module.weight)

            if module.bias is not None:
                nn.init.zeros_(module.bias)
            return

        if isinstance(module, nn.Linear):
            if name == "selu":
                nn.init.lecun_normal_(module.weight)
            elif name == "leaky_relu":
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_in",
                    nonlinearity="leaky_relu",
                    a=slope,
                )
            elif name in {"relu", "gelu", "silu", "elu"}:
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
            else:
                nn.init.xavier_uniform_(module.weight)

            if module.bias is not None:
                nn.init.zeros_(module.bias)
            return

        if isinstance(module, (BatchNorm1d, BatchNorm2d)) and module.affine:
            # Zero-initializing the last normalization in a residual branch makes
            # the block start close to an identity mapping.
            nn.init.constant_(module.bn.weight, 0.0 if module.is_last else 1.0)
            nn.init.zeros_(module.bn.bias)

    return _init


def get_normalization_1d(method, dim, is_last):
    """Build a normalization layer for inputs of shape ``[..., dim]``.

    Args:
        method: ``"batch"``, ``"layer"`` or ``"none"``.
        dim: Number of features.
        is_last: Whether the layer is the last normalization of a residual
            branch (used by ``"batch"``).

    Returns:
        Normalization module.

    Raises:
        ValueError: If ``method`` is not supported.
    """
    method = method.lower()
    if method == "batch":
        return BatchNorm1d(dim, is_last=is_last)
    if method == "layer":
        return LayerNorm1d(dim)
    if method == "none":
        return nn.Identity()
    raise ValueError(f"'{method}' is not supported for normalization layer.")


def get_normalization_2d(method, dim, is_last):
    """Build a normalization layer for inputs of shape ``[..., C, H, W]``.

    Args:
        method: ``"batch"``, ``"layer"``, ``"group"``, ``"instance"`` or
            ``"none"``.
        dim: Number of channels.
        is_last: Whether the layer is the last normalization of a residual
            branch (used by ``"batch"``).

    Returns:
        Normalization module.

    Raises:
        ValueError: If ``method`` is not supported.
    """
    method = method.lower()
    if method == "batch":
        return BatchNorm2d(dim, is_last=is_last)
    if method == "layer":
        return LayerNorm2d(dim)
    if method == "group":
        return GroupNorm2d(dim)
    if method == "instance":
        return InstanceNorm2d(dim)
    if method == "none":
        return nn.Identity()
    raise ValueError(f"'{method}' is not supported for normalization layer.")


class ResidualMLPBlock(nn.Module):
    """Pre-activation MLP block (norm, activation, linear; twice) with an optional residual connection."""

    def __init__(
        self,
        hidden_dim,
        expansion_factor=1,
        activation_cls=nn.ReLU,
        activation_args=None,
        normalization="none",
        use_residual=True,
        use_spectral_norm=False,
    ):
        """Initialize the block.

        Args:
            hidden_dim: Input and output dimension.
            expansion_factor: Width multiplier of the inner layer.
            activation_cls: Activation class.
            activation_args: Positional arguments of the activation.
            normalization: Normalization method (see ``get_normalization_1d``).
            use_residual: Whether to add the input to the output. The second
                linear layer then starts at zero.
            use_spectral_norm: Whether to apply spectral normalization to the
                linear layers.
        """
        super().__init__()
        activation_args = activation_args or []
        expanded_dim = hidden_dim * expansion_factor

        self.use_residual = use_residual
        self.norm1 = get_normalization_1d(normalization, hidden_dim, is_last=False)
        self.norm2 = get_normalization_1d(normalization, expanded_dim, is_last=False)
        self.fc1 = _maybe_spectral_norm(nn.Linear(hidden_dim, expanded_dim), use_spectral_norm)
        self.act1 = activation_cls(*activation_args)
        self.fc2 = _maybe_spectral_norm(nn.Linear(expanded_dim, hidden_dim), use_spectral_norm)
        self.act2 = activation_cls(*activation_args)

        self.apply(init_residual_net(activation_cls(*activation_args)))
        if use_residual:
            # Start the residual branch at zero so the block behaves like identity at init.
            nn.init.zeros_(self.fc2.weight)

    def forward(self, x):
        """Apply the block to ``x`` of shape ``[..., hidden_dim]``."""
        residual = x
        x = self.fc1(self.act1(self.norm1(x)))
        x = self.fc2(self.act2(self.norm2(x)))
        if self.use_residual:
            x = x + residual
        return x


class MLPBlock(nn.Module):
    """Pre-activation linear layer: norm, optional activation, then linear."""

    def __init__(
        self,
        in_dim,
        out_dim,
        activation_cls=nn.ReLU,
        activation_args=None,
        normalization="none",
        use_activation=True,
        use_orthogonal=False,
        use_spectral_norm=False,
    ):
        """Initialize the layer.

        Args:
            in_dim: Input dimension.
            out_dim: Output dimension.
            activation_cls: Activation class.
            activation_args: Positional arguments of the activation.
            normalization: Normalization method (see ``get_normalization_1d``).
            use_activation: Whether to apply the activation before the linear
                layer.
            use_orthogonal: Whether to parametrize the linear layer as
                orthogonal.
            use_spectral_norm: Whether to apply spectral normalization to the
                linear layer.
        """
        super().__init__()
        activation_args = activation_args or []

        self.norm = get_normalization_1d(normalization, in_dim, is_last=False)
        self.fc = nn.Linear(in_dim, out_dim)
        if use_orthogonal:
            self.fc = orthogonal(self.fc)
        if use_spectral_norm:
            self.fc = spectral_norm(self.fc)

        self.activation = activation_cls(*activation_args) if use_activation else nn.Identity()
        self.apply(init_residual_net(activation_cls(*activation_args)))

    def forward(self, x):
        """Apply the layer to ``x`` of shape ``[..., in_dim]``."""
        return self.fc(self.activation(self.norm(x)))


class ResidualMLP(nn.Module):
    """MLP with an input projection, a stack of ``ResidualMLPBlock`` layers and an output ``MLPBlock``."""

    def __init__(
        self,
        in_dim,
        out_dim,
        hidden_dim=64,
        num_layers=1,
        expansion_factor=1,
        activation_cls=nn.ReLU,
        activation_args=None,
        normalization="none",
        use_residual=True,
        use_spectral_norm=False,
        use_orthogonal=False,
    ):
        """Initialize the network.

        Args:
            in_dim: Input dimension.
            out_dim: Output dimension.
            hidden_dim: Width of the residual blocks.
            num_layers: Number of residual blocks.
            expansion_factor: Width multiplier inside the residual blocks.
            activation_cls: Activation class.
            activation_args: Positional arguments of the activation.
            normalization: Normalization method of the residual blocks (see
                ``get_normalization_1d``).
            use_residual: Whether the residual blocks use skip connections.
            use_spectral_norm: Whether to apply spectral normalization to the
                linear layers.
            use_orthogonal: Whether to parametrize the output layer as
                orthogonal.
        """
        super().__init__()
        activation_args = activation_args or []

        self.out_dim = out_dim
        self.layers = nn.ModuleList()
        self.first_layer = _maybe_spectral_norm(nn.Linear(in_dim, hidden_dim), use_spectral_norm)
        self.first_layer.apply(init_residual_net(activation_cls(*activation_args)))

        for _ in range(num_layers):
            self.layers.append(
                ResidualMLPBlock(
                    hidden_dim=hidden_dim,
                    expansion_factor=expansion_factor,
                    activation_cls=activation_cls,
                    activation_args=activation_args,
                    normalization=normalization,
                    use_residual=use_residual,
                    use_spectral_norm=use_spectral_norm,
                )
            )

        self.final_layer = MLPBlock(
            in_dim=hidden_dim,
            out_dim=out_dim,
            activation_cls=activation_cls,
            activation_args=activation_args,
            normalization="none",
            use_orthogonal=use_orthogonal,
            use_spectral_norm=use_spectral_norm,
            use_activation=True,
        )

    def forward(self, x):
        """Map ``x`` of shape ``[..., in_dim]`` to ``[..., out_dim]``."""
        x = self.first_layer(x)
        for layer in self.layers:
            x = layer(x)
        return self.final_layer(x)


class ResidualCNNBlock(nn.Module):
    """Pre-activation residual block with two 3x3 convolutions."""

    def __init__(
        self,
        in_channels,
        out_channels,
        activation_cls=nn.ReLU,
        activation_args=None,
        normalization="batch",
        use_residual=True,
        use_spectral_norm=False,
        use_conv_shortcut=False,
    ):
        """Initialize the block.

        Args:
            in_channels: Input channels.
            out_channels: Output channels.
            activation_cls: Activation class.
            activation_args: Positional arguments of the activation.
            normalization: Normalization method (see ``get_normalization_2d``).
            use_residual: Whether to add the (projected) input to the output.
                The second convolution then starts at zero.
            use_spectral_norm: Whether to apply spectral normalization to the
                convolutions.
            use_conv_shortcut: Whether the shortcut projection uses a 3x3
                convolution instead of a 1x1 convolution when the channel
                counts differ.
        """
        super().__init__()
        activation_args = activation_args or []

        self.activation = activation_cls(*activation_args)
        self.use_residual = use_residual
        self.norm1 = get_normalization_2d(normalization, in_channels, is_last=False)
        self.conv1 = _maybe_spectral_norm(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True),
            use_spectral_norm,
        )
        self.norm2 = get_normalization_2d(normalization, out_channels, is_last=True)
        self.conv2 = _maybe_spectral_norm(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True),
            use_spectral_norm,
        )

        if use_residual and in_channels != out_channels:
            if use_conv_shortcut:
                self.shortcut = nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )
            else:
                self.shortcut = nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
        else:
            self.shortcut = nn.Identity()

        self.apply(init_residual_net(activation_cls(*activation_args)))
        if use_residual:
            nn.init.zeros_(self.conv2.weight)

    def forward(self, x):
        """Apply the block to ``x`` of shape ``[N, in_channels, H, W]``."""
        out = self.norm1(x)
        out = self.activation(out)
        out = self.conv1(out)

        out = self.norm2(out)
        out = self.activation(out)
        out = self.conv2(out)

        if self.use_residual:
            out = out + self.shortcut(x)
        return out


class CNNBlock(nn.Module):
    """Pre-activation convolution: norm, optional activation, then convolution."""

    def __init__(
        self,
        in_channels,
        out_channels,
        activation_cls=nn.ReLU,
        activation_args=None,
        normalization="none",
        use_spectral_norm=False,
        use_activation=True,
        kernel_size=3,
        stride=1,
        padding=1,
    ):
        """Initialize the layer.

        Args:
            in_channels: Input channels.
            out_channels: Output channels.
            activation_cls: Activation class.
            activation_args: Positional arguments of the activation.
            normalization: Normalization method (see ``get_normalization_2d``).
            use_spectral_norm: Whether to apply spectral normalization to the
                convolution.
            use_activation: Whether to apply the activation before the
                convolution.
            kernel_size: Convolution kernel size.
            stride: Convolution stride.
            padding: Convolution padding.
        """
        super().__init__()
        activation_args = activation_args or []

        self.activation = activation_cls(*activation_args) if use_activation else nn.Identity()
        self.norm = get_normalization_2d(normalization, in_channels, is_last=False)
        self.conv = _maybe_spectral_norm(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=True,
            ),
            use_spectral_norm,
        )

        self.apply(init_residual_net(activation_cls(*activation_args)))

    def forward(self, x):
        """Apply the layer to ``x`` of shape ``[N, in_channels, H, W]``."""
        out = self.norm(x)
        out = self.activation(out)
        return self.conv(out)


class DownSampleBlock(nn.Module):
    """Pre-activation residual block that halves the spatial resolution with average pooling."""

    def __init__(
        self,
        in_channels,
        out_channels,
        normalization="none",
        activation_args=None,
        activation_cls=nn.ReLU,
        use_spectral_norm=False,
    ):
        """Initialize the block.

        Args:
            in_channels: Input channels.
            out_channels: Output channels.
            normalization: Normalization method (see ``get_normalization_2d``).
            activation_cls: Activation class.
            activation_args: Positional arguments of the activation.
            use_spectral_norm: Whether to apply spectral normalization to the
                convolutions.
        """
        super().__init__()
        activation_args = activation_args or []

        self.activation = activation_cls(*activation_args)
        self.norm1 = get_normalization_2d(normalization, in_channels, is_last=False)
        self.conv1 = _maybe_spectral_norm(
            nn.Conv2d(in_channels, out_channels, 3, stride=1, padding=1),
            use_spectral_norm,
        )
        self.norm2 = get_normalization_2d(normalization, out_channels, is_last=True)
        self.conv2 = _maybe_spectral_norm(
            nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1),
            use_spectral_norm,
        )

        self.down = nn.AvgPool2d(kernel_size=2, stride=2)
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                _maybe_spectral_norm(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=True),
                    use_spectral_norm,
                ),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        """Map ``x`` of shape ``[N, in_channels, H, W]`` to ``[N, out_channels, H / 2, W / 2]``."""
        h = self.norm1(x)
        h = self.activation(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = self.activation(h)
        h = self.conv2(h)
        h = self.down(h)

        s = self.shortcut(x)
        s = self.down(s)
        return h + s


class UpSampleBlock(nn.Module):
    """Pre-activation residual block that doubles the spatial resolution."""

    def __init__(
        self,
        in_channels,
        out_channels,
        normalization="none",
        activation_args=None,
        activation_cls=nn.ReLU,
        use_spectral_norm=False,
        upsample_mode="nearest",
    ):
        """Initialize the block.

        Args:
            in_channels: Input channels.
            out_channels: Output channels.
            normalization: Normalization method (see ``get_normalization_2d``).
            activation_cls: Activation class.
            activation_args: Positional arguments of the activation.
            use_spectral_norm: Whether to apply spectral normalization to the
                convolutions.
            upsample_mode: Interpolation mode of ``nn.Upsample``.
        """
        super().__init__()
        activation_args = activation_args or []

        self.use_residual = True
        self.activation = activation_cls(*activation_args)
        self.norm1 = get_normalization_2d(normalization, in_channels, is_last=False)
        self.conv1 = _maybe_spectral_norm(
            nn.Conv2d(in_channels, out_channels, 3, stride=1, padding=1),
            use_spectral_norm,
        )
        self.norm2 = get_normalization_2d(normalization, out_channels, is_last=True)
        self.conv2 = _maybe_spectral_norm(
            nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1),
            use_spectral_norm,
        )

        self.upsample = nn.Upsample(scale_factor=2, mode=upsample_mode)
        self.shortcut = nn.Sequential(
            nn.Upsample(scale_factor=2, mode=upsample_mode),
            _maybe_spectral_norm(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=True),
                use_spectral_norm,
            ),
        )

    def forward(self, x):
        """Map ``x`` of shape ``[N, in_channels, H, W]`` to ``[N, out_channels, 2H, 2W]``."""
        out = self.norm1(x)
        out = self.activation(out)

        # Upsample before the first conv so both the residual path and main path
        # operate at the target spatial resolution.
        out = self.upsample(out)
        out = self.conv1(out)

        out = self.norm2(out)
        out = self.activation(out)
        out = self.conv2(out)

        if self.use_residual:
            out = out + self.shortcut(x)
        return out


class Normalizer(nn.Module):
    """Normalize data with dataset statistics and map decoder outputs back.

    The statistics come from ``set_global_x_stats`` (mean, standard deviation,
    minimum and maximum) or ``set_global_x_range`` (bounds of the space).
    """

    def __init__(self, name, method, x_shape, axis=-1, squash="none"):
        """Initialize the normalizer.

        Args:
            name: Name of the normalized quantity.
            method: Normalization method; see
                :func:`mirror.networks.utils.normalize_tensor`. ``"range"`` uses the
                bounds from ``set_global_x_range``; the other methods use the
                statistics from ``set_global_x_stats``.
            x_shape: Shape of one sample.
            axis: Channel axis, counted from the end (negative).
            squash: Output squashing in ``denormalize``: ``"none"`` or
                ``"tanh"``.
        """
        super().__init__()
        assert axis < 0

        self.name = name
        self._method = method
        self._x_shape = x_shape
        self._axis = axis
        self._squash = squash

        self._global_x_mean = None
        self._global_x_std = None
        self._global_x_min = None
        self._global_x_max = None
        self._global_x_lb = None
        self._global_x_ub = None
        self._global_x_mean_norm = None
        self._global_x_stats_set = False
        self._global_x_range_set = False

        if self._squash.lower() == "tanh" and self._method not in ("minmax", "range", "none"):
            print(
                f"Warning: When using '{self._squash}' as the final layer, \n"
                f"it is recommended to use 'minmax', 'range' or 'none' as the "
                f"normalization method for x, \n"
                f"but got '{self._method}'"
            )

    @property
    def axis(self):
        """Channel axis (negative)."""
        return self._axis

    @property
    def dim(self):
        """Channel axis (negative); same as ``axis``."""
        return self._axis

    @property
    def method(self):
        """Normalization method."""
        return self._method

    def set_global_x_range(self, x_lb, x_ub):
        """Set the per-channel bounds used by the ``"range"`` method.

        Args:
            x_lb: Lower bounds.
            x_ub: Upper bounds.
        """
        x_lb = torch.tensor(x_lb, dtype=torch.float32)
        x_ub = torch.tensor(x_ub, dtype=torch.float32)
        assert torch.all(x_ub >= x_lb)

        self._global_x_lb = x_lb
        self._global_x_ub = x_ub
        self._global_x_range_set = True
        self._global_x_mean_norm = None

        if self._global_x_stats_set:
            assert torch.all(self._global_x_mean <= x_ub), (
                f"Global x_mean {self._global_x_mean} is not compatible with x_ub {x_ub}."
            )
            assert torch.all(self._global_x_mean >= x_lb), (
                f"Global x_mean {self._global_x_mean} is not compatible with x_lb {x_lb}."
            )


    def set_global_x_stats(self, x_mean, x_std, x_min, x_max):
        """Set the per-channel dataset statistics.

        Args:
            x_mean: Means.
            x_std: Standard deviations.
            x_min: Minimums.
            x_max: Maximums.
        """
        x_mean = torch.tensor(x_mean, dtype=torch.float32)
        x_std = torch.tensor(x_std, dtype=torch.float32)
        x_min = torch.tensor(x_min, dtype=torch.float32)
        x_max = torch.tensor(x_max, dtype=torch.float32)
        assert torch.all(x_max >= x_mean) and torch.all(x_mean >= x_min)

        self._global_x_mean = x_mean
        self._global_x_std = x_std
        self._global_x_min = x_min
        self._global_x_max = x_max
        self._global_x_stats_set = True
        self._global_x_mean_norm = None

        if self._global_x_range_set:
            assert torch.all(x_mean <= self._global_x_ub), (
                f"Global x_mean {x_mean} is not compatible with x_ub {self._global_x_ub}."
            )
            assert torch.all(x_mean >= self._global_x_lb), (
                f"Global x_mean {x_mean} is not compatible with x_lb {self._global_x_lb}."
            )


    def _get_x_mean_norm(self):
        """Return the normalized dataset mean, shaped to broadcast against a batch."""
        shape = [1 for _ in range(len(self._x_shape) + 1)]
        shape[self._axis] = -1
        return self._normalize_x(self._global_x_mean.reshape(*shape))

    def get_x_norm_status(self, device, method=None):
        """Return the statistics that a normalization method needs.

        Args:
            device: Torch device for the returned tensors.
            method: Normalization method. Defaults to the normalizer's method.

        Returns:
            ``(x_mean, x_std, x_min, x_max)``. Entries that the method does not
            use are ``None``.

        Raises:
            ValueError: If ``method`` is not supported.
        """
        method = self._method if method is None else method

        x_mean = None
        x_std = None
        x_min = None
        x_max = None

        if method in ("mean", "std", "standard", "scale"):
            assert self._global_x_stats_set
            x_mean = self._global_x_mean.to(device)
            x_std = self._global_x_std.to(device)
        elif method == "minmax":
            assert self._global_x_stats_set
            x_min = self._global_x_min.to(device)
            x_max = self._global_x_max.to(device)
            assert torch.isfinite(x_min).all(), "Global x_min contains non-finite values."
            assert torch.isfinite(x_max).all(), "Global x_max contains non-finite values."
        elif method == "range":
            assert self._global_x_range_set
            x_min = self._global_x_lb.to(device)
            x_max = self._global_x_ub.to(device)
            assert torch.isfinite(x_min).all(), "Global x_lb contains non-finite values."
            assert torch.isfinite(x_max).all(), "Global x_ub contains non-finite values."
        elif method == "none":
            pass
        else:
            raise ValueError(f"Normalization method {method} is not supported.")

        return x_mean, x_std, x_min, x_max

    @property
    def global_x_mean_norm(self):
        """Normalized dataset mean (cached; a copy is returned)."""
        if self._global_x_mean_norm is None:
            self._global_x_mean_norm = self._get_x_mean_norm()
        return self._global_x_mean_norm.clone()

    def _normalize_x(self, x, method=None):
        """Normalize ``x`` with the given method.

        Args:
            x: Tensor to normalize.
            method: Normalization method. Defaults to the normalizer's method.

        Returns:
            Normalized tensor.
        """
        x_mean, x_std, x_min, x_max = self.get_x_norm_status(device=x.device, method=method)
        x = normalize_tensor(
            x=x,
            x_mean=x_mean,
            x_std=x_std,
            x_min=x_min,
            x_max=x_max,
            method=self._method if method is None else method,
            dim=self._axis,
        )
        return x.to(x.device)

    def normalize(self, x, method=None, zero_mean=False):
        """Normalize ``x``.

        Args:
            x: Tensor to normalize.
            method: Normalization method. Defaults to the normalizer's method.
            zero_mean: Whether to also subtract the normalized dataset mean.

        Returns:
            Normalized tensor.
        """
        x = self._normalize_x(x, method=method)
        if zero_mean:
            return x - self.global_x_mean_norm.to(x.device)
        return x

    def denormalize(self, x):
        """Map a decoder output back to the data domain.

        The decoder output is centered at zero, so the normalized dataset mean is
        added back (inside ``tanh`` when ``squash`` is ``"tanh"``) before the
        normalization is inverted.

        Args:
            x: Decoder output.

        Returns:
            Tensor in the data domain.

        Raises:
            ValueError: If ``squash`` is not supported.
        """
        x_mean, x_std, x_min, x_max = self.get_x_norm_status(device=x.device)
        x_global_mean = self.global_x_mean_norm.to(x.device)

        # Decoders predict values centered around zero, so add back the normalized
        # dataset mean before mapping to the original data domain.
        if self._squash == "none":
            x = x + x_global_mean
        elif self._squash == "tanh":
            x = x + torch.atanh(x_global_mean)
            x = torch.tanh(x)
        else:
            raise ValueError(f"squashing function {self._squash} is not supported.")

        x = denormalize_tensor(
            x=x,
            x_mean=x_mean,
            x_std=x_std,
            x_min=x_min,
            x_max=x_max,
            method=self._method,
            dim=self._axis,
        )
        return x.to(x.device)
