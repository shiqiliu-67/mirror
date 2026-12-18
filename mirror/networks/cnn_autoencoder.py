"""Convolutional autoencoder for image observations (stage 1)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mirror.networks.blocks import (
    CNNBlock,
    DownSampleBlock,
    Flatten2d,
    MLPBlock,
    Normalizer,
    ResidualCNNBlock,
    UpSampleBlock,
)


# Encoder backbone.
class CNNEncoder(nn.Module):
    """Convolutional encoder.

    A stem convolution, residual stages that halve the resolution between
    consecutive stages, residual bottleneck blocks, optional global pooling and
    a linear projection to the latent.
    """

    def __init__(
        self,
        in_shape,                # (C, H, W)
        latent_dim,
        hidden_dims=(4, 8, 16, 32, 64),
        num_res_blocks=0,
        mid_dims=(64, 64),
        activation_cls=nn.ReLU,
        activation_args=None,
        normalization="none",
        pooling="none",          # "none", "max", "avg"/"mean"
        use_residual=True,
        use_spectral_norm=False,
        use_orthogonal=False,
        verbose=False,
    ):
        """Initialize the encoder.

        Args:
            in_shape: Input shape ``(C, H, W)``.
            latent_dim: Output dimension, or ``None`` to skip the final
                projection and return the feature map.
            hidden_dims: Channels of the resolution stages.
            num_res_blocks: Residual blocks per stage before each downsampling.
            mid_dims: Output channels of the bottleneck residual blocks.
            activation_cls: Activation class.
            activation_args: Positional arguments of the activation.
            normalization: Normalization of the blocks (see
                ``get_normalization_2d``).
            pooling: ``"none"``, ``"max"`` or ``"avg"``/``"mean"`` (global
                pooling to 1x1).
            use_residual: Whether the residual blocks use skip connections.
            use_spectral_norm: Whether to apply spectral normalization to the
                convolutions.
            use_orthogonal: Whether to parametrize the final linear layer as
                orthogonal.
            verbose: Whether to print the layer sizes.

        Raises:
            ValueError: If ``pooling`` is not supported.
        """
        super().__init__()
        activation_args = activation_args or []

        self.latent_dim = latent_dim
        self.hidden_dims = list(hidden_dims)
        self.pooling = pooling
        self.verbose = verbose
        self.layers = nn.ModuleList()

        if self.verbose:
            print("CNNEncoder hidden dims:", " -> ".join(map(str, self.hidden_dims)))

        in_channels, in_height, in_width = in_shape


        # 1. Stem conv: in_channels -> hidden_dims[0] (no spatial change)

        if self.hidden_dims:
            self.layers.append(
                CNNBlock(
                    in_channels=in_channels,
                    out_channels=self.hidden_dims[0],
                    activation_cls=activation_cls,
                    activation_args=activation_args,
                    normalization="none",
                    use_spectral_norm=use_spectral_norm,
                    use_activation=False,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )
            )
            current_channels = self.hidden_dims[0]
        else:
            current_channels = in_channels


        # 2. Downsampling stages with residual blocks.
        #    For each stage i: [num_res_blocks of ResBlock(C,C)] + DownSample(C, next_C)

        for i in range(len(self.hidden_dims) - 1):
            # Regular residual blocks at this resolution.
            for _ in range(num_res_blocks):
                self.layers.append(
                    ResidualCNNBlock(
                        self.hidden_dims[i],
                        self.hidden_dims[i],
                        activation_cls=activation_cls,
                        activation_args=activation_args,
                        normalization=normalization,
                        use_residual=use_residual,
                        use_spectral_norm=use_spectral_norm,
                    )
                )

            # Downsample and change channel count.
            self.layers.append(
                DownSampleBlock(
                    self.hidden_dims[i],
                    self.hidden_dims[i + 1],
                    normalization=normalization,
                    activation_args=activation_args,
                    activation_cls=activation_cls,
                    use_spectral_norm=use_spectral_norm,
                )
            )
            current_channels = self.hidden_dims[i + 1]


        # 3. Mid / bottleneck residual blocks.
        # Mid_dims can optionally change channels at the bottleneck.

        mid_dims = tuple(mid_dims) if mid_dims is not None else tuple()
        mid_dim_seq = [] if len(mid_dims) == 0 else [current_channels] + list(mid_dims)
        for i in range(len(mid_dim_seq) - 1):
            self.layers.append(
                ResidualCNNBlock(
                    mid_dim_seq[i],
                    mid_dim_seq[i + 1],
                    activation_cls=activation_cls,
                    activation_args=activation_args,
                    normalization=normalization,
                    use_residual=use_residual,
                    use_spectral_norm=use_spectral_norm,
                    )
                )

        # Final channel count after mid blocks.
        final_channels = mid_dim_seq[-1] if mid_dim_seq else current_channels


        # 4. Optional spatial pooling (e.g., to 1x1)

        if pooling == "max":
            self.layers.append(nn.AdaptiveMaxPool2d((1, 1)))
        elif pooling in ("avg", "mean"):
            self.layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        elif pooling == "none":
            self.layers.append(nn.Identity())
        else:
            raise ValueError(f"{pooling} pooling is not supported")

        # Compute spatial size after downsampling.
        num_downsamples = max(len(self.hidden_dims) - 1, 0)
        if pooling == "none":
            down_factor = 2 ** num_downsamples
            assert in_height % down_factor == 0 and in_width % down_factor == 0, (
                f"Input spatial size {(in_height, in_width)} not divisible by 2^{num_downsamples} "
                "given number of downsampling stages."
            )
            self.init_spatial = [in_height // down_factor, in_width // down_factor]
        else:
            # Adaptive pool forces 1x1.
            self.init_spatial = [1, 1]

        # Feature map shape at encoder output (before flatten)
        self.feature_shape = (final_channels, self.init_spatial[0], self.init_spatial[1])
        self.feature_dim = final_channels * self.init_spatial[0] * self.init_spatial[1]

        if self.verbose:
            print(
                f"CNNEncoder latent feature dim: {self.feature_dim} = "
                f"{final_channels} * {self.init_spatial[0]} * {self.init_spatial[1]}"
            )


        # 5. Flatten + linear projection to latent_dim (optional)

        if latent_dim is not None:
            self.layers.append(Flatten2d())
            self.layers.append(
                MLPBlock(
                    in_dim=self.feature_dim,
                    out_dim=latent_dim,
                    activation_cls=activation_cls,
                    activation_args=activation_args,
                    normalization=normalization,
                    use_orthogonal=use_orthogonal,
                )
            )

    def forward(self, x):
        """Encode images ``[N, C, H, W]`` to ``[N, latent_dim]``."""
        for layer in self.layers:
            x = layer(x)
        return x


# Decoder that mirrors the encoder.
class CNNDecoder(nn.Module):
    """Convolutional decoder that mirrors ``CNNEncoder``.

    A linear projection to the bottleneck feature map, residual bottleneck
    blocks, residual stages that double the resolution between consecutive
    stages, and a final convolution to the image channels.
    """

    def __init__(
        self,
        in_shape,                      # (C, H, W) of the output image.
        latent_dim,
        hidden_dims=(64, 32, 16, 8, 4),
        num_res_blocks=0,
        mid_dims=(64,),               # Sequence of bottleneck channels, first must match encoder bottleneck.
        activation_cls=nn.ReLU,
        activation_args=None,
        normalization="none",
        use_residual=True,
        use_spectral_norm=False,
        verbose=False,
    ):
        """Initialize the decoder.

        Args:
            in_shape: Output image shape ``(C, H, W)``.
            latent_dim: Latent dimension.
            hidden_dims: Channels of the resolution stages.
            num_res_blocks: Residual blocks per stage before each upsampling.
            mid_dims: Channels of the bottleneck blocks. The first entry is the
                channel count of the bottleneck feature map.
            activation_cls: Activation class.
            activation_args: Positional arguments of the activation.
            normalization: Normalization of the blocks (see
                ``get_normalization_2d``).
            use_residual: Whether the residual blocks use skip connections.
            use_spectral_norm: Whether to apply spectral normalization to the
                convolutions of the blocks.
            verbose: Whether to print the layer sizes.

        Raises:
            ValueError: If ``hidden_dims`` is empty.
        """
        super().__init__()
        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims must contain at least one entry.")

        activation_args = activation_args or []
        self.in_shape = in_shape
        self.hidden_dims = list(hidden_dims)
        self.verbose = verbose

        if self.verbose:
            print("CNNDecoder hidden dims:", " -> ".join(map(str, self.hidden_dims)))

        image_channels, image_height, image_width = in_shape


        # 1. Determine bottleneck spatial size (must mirror encoder)

        num_upsamples = max(len(self.hidden_dims) - 1, 0)
        down_factor = 2 ** num_upsamples
        assert image_height % down_factor == 0 and image_width % down_factor == 0, (
            f"Output spatial size {(image_height, image_width)} not divisible by 2^{num_upsamples} "
            "given number of upsampling stages."
        )
        self.init_spatial = [image_height // down_factor, image_width // down_factor]


        # 2. Bottleneck / mid dims.
        #    mid_dim_seq[0] = bottleneck channels from encoder
        #    mid_dim_seq[-1] = hidden_dims[0] (first upsampling stage input)

        mid_dims = tuple(mid_dims) if mid_dims is not None else tuple()
        assert len(mid_dims) >= 1, "mid_dims should contain at least the encoder bottleneck channels."

        bottleneck_channels = mid_dims[0]
        first_up_channels = self.hidden_dims[0]
        mid_dim_seq = list(mid_dims) + [first_up_channels]


        # 3. Linear layer from latent -> bottleneck feature map.

        self.feature_shape = (bottleneck_channels, self.init_spatial[0], self.init_spatial[1])
        self.feature_dim = bottleneck_channels * self.init_spatial[0] * self.init_spatial[1]

        if self.verbose:
            print(
                f"CNNDecoder feature dim: {self.feature_dim} = "
                f"{bottleneck_channels} * {self.init_spatial[0]} * {self.init_spatial[1]}"
            )

        self.fc = MLPBlock(
            in_dim=latent_dim,
            out_dim=self.feature_dim,
            activation_cls=activation_cls,
            activation_args=activation_args,
            normalization=normalization,
        )


        # 4. Mid residual blocks at bottleneck resolution.

        self.layers = nn.ModuleList()
        for i in range(len(mid_dim_seq) - 1):
            self.layers.append(
                ResidualCNNBlock(
                    mid_dim_seq[i],
                    mid_dim_seq[i + 1],
                    activation_cls=activation_cls,
                    activation_args=activation_args,
                    normalization=normalization,
                    use_residual=use_residual,
                    use_spectral_norm=use_spectral_norm,
                    )
                )


        # 5. Upsampling stages.

        for i in range(len(self.hidden_dims) - 1):
            # Regular residual blocks at this resolution.
            for _ in range(num_res_blocks):
                self.layers.append(
                    ResidualCNNBlock(
                        self.hidden_dims[i],
                        self.hidden_dims[i],
                        activation_cls=activation_cls,
                        activation_args=activation_args,
                        normalization=normalization,
                        use_residual=use_residual,
                        use_spectral_norm=use_spectral_norm,
                    )
                )

            # Upsample + channel change.
            self.layers.append(
                UpSampleBlock(
                    self.hidden_dims[i],
                    self.hidden_dims[i + 1],
                    normalization=normalization,
                    activation_args=activation_args,
                    activation_cls=activation_cls,
                    use_spectral_norm=use_spectral_norm,
                    upsample_mode="bilinear",
                    )
                )


        # 6. Final conv to image channels.

        self.final = nn.Conv2d(
            in_channels=self.hidden_dims[-1],
            out_channels=image_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

    def forward(self, z):
        """Decode latents ``[N, latent_dim]`` to images ``[N, C, H, W]``."""
        # The latent first expands back to the encoder bottleneck feature map,
        # then the residual/upsample stack reconstructs the image.
        x = self.fc(z).reshape(*z.shape[:-1], *self.feature_shape)
        for layer in self.layers:
            x = layer(x)
        x = self.final(x)

        # Sanity check on spatial size.
        target_height, target_width = self.in_shape[-2:]
        assert x.shape[-2] == target_height and x.shape[-1] == target_width
        return x


# VAE combining encoder + latent projections + decoder.
class CNNAutoencoder(nn.Module):
    """Convolutional autoencoder for image observations.

    Inputs are normalized with the ``Normalizer`` given to ``set_normalizer``
    and decoder outputs are denormalized. With ``use_spherical_latent`` the
    latent is projected onto the unit sphere and the model is deterministic;
    otherwise ``use_reparameterize`` makes it a Gaussian VAE.
    """

    def __init__(
        self,
        name,
        in_shape=(3, 128, 128),
        latent_dim=32,
        encoder_hidden_dims=(4, 8, 16, 32, 64),
        decoder_hidden_dims=(64, 32, 16, 8, 4),
        encoder_n_res_blocks=0,
        decoder_n_res_blocks=0,
        encoder_mid_dims=(64,),
        decoder_mid_dims=(64,),
        activation_cls="ReLU",
        activation_args=None,
        encoder_normalization="layer",
        decoder_normalization="none",
        encoder_spectral_norm=False,
        decoder_spectral_norm=False,
        encoder_pooling="none",
        use_residual=True,
        use_reparameterize=True,
        use_spherical_latent=False,
        use_orthogonal=False,
    ):
        """Initialize the autoencoder.

        Args:
            name: Observation mode. Used in error messages.
            in_shape: Image shape ``(C, H, W)``.
            latent_dim: Latent dimension.
            encoder_hidden_dims: Stage channels of the encoder.
            decoder_hidden_dims: Stage channels of the decoder.
            encoder_n_res_blocks: Residual blocks per encoder stage.
            decoder_n_res_blocks: Residual blocks per decoder stage.
            encoder_mid_dims: Bottleneck channels of the encoder.
            decoder_mid_dims: Bottleneck channels of the decoder.
            activation_cls: Name of a ``torch.nn`` activation class, for example
                ``"SiLU"``.
            activation_args: Positional arguments of the activation.
            encoder_normalization: Normalization of the encoder blocks.
            decoder_normalization: Normalization of the decoder blocks.
            encoder_spectral_norm: Whether to apply spectral normalization in the
                encoder.
            decoder_spectral_norm: Whether to apply spectral normalization in the
                decoder.
            encoder_pooling: Global pooling of the encoder: ``"none"``, ``"max"``
                or ``"avg"``.
            use_residual: Whether the residual blocks use skip connections.
            use_reparameterize: Whether to sample the latent with the
                reparameterization trick. Ignored with spherical latents.
            use_spherical_latent: Whether to project the latent onto the unit
                sphere.
            use_orthogonal: Whether to parametrize the final linear layer of the
                encoder as orthogonal.
        """
        super().__init__()
        self.name = name
        self.in_shape = in_shape
        self.latent_dim = latent_dim
        self.normalizer = None
        self.use_reparameterize = use_reparameterize
        self.use_spherical_latent = use_spherical_latent
        self._running_x_mean = None
        self._running_x_std = None
        self._running_mu_mean = None
        self._running_mu_std = None

        if self.use_spherical_latent:
            # Spherical latents are deterministic.
            self.use_reparameterize = False

        activation_cls = getattr(nn, activation_cls)
        activation_args = [] if activation_args is None else activation_args

        self.encoder = CNNEncoder(
            in_shape=in_shape,
            latent_dim=2 * latent_dim if self.use_reparameterize else latent_dim,
            hidden_dims=encoder_hidden_dims,
            num_res_blocks=encoder_n_res_blocks,
            mid_dims=encoder_mid_dims,
            activation_cls=activation_cls,
            activation_args=activation_args,
            normalization=encoder_normalization,
            pooling=encoder_pooling,
            use_residual=use_residual,
            use_spectral_norm=encoder_spectral_norm,
            use_orthogonal=use_orthogonal,
        )
        self.decoder = CNNDecoder(
            in_shape=in_shape,
            latent_dim=latent_dim,
            hidden_dims=decoder_hidden_dims,
            num_res_blocks=decoder_n_res_blocks,
            mid_dims=decoder_mid_dims,
            activation_cls=activation_cls,
            activation_args=activation_args,
            normalization=decoder_normalization,
            use_residual=use_residual,
            use_spectral_norm=decoder_spectral_norm,
        )

        assert self.encoder.feature_dim == self.decoder.feature_dim, (
            f"CNN VAE '{self.name}' Error: Encoder feature dim {self.encoder.feature_dim} "
            f"does not match decoder feature dim {self.decoder.feature_dim}."
        )

        last_layer = self.encoder.layers[-1].fc
        with torch.no_grad():
            nn.init.orthogonal_(last_layer.weight, 0.01)
            if last_layer.bias is not None:
                nn.init.constant_(last_layer.bias, 0.0)
                if self.use_reparameterize:
                    nn.init.constant_(last_layer.bias[latent_dim:], -5.0)

    def get_last_layer(self):
        """Return the weight of the last decoder layer."""
        return self.decoder.final.weight

    @property
    def running_x_mean(self):
        """Per-channel mean of the last normalized training batch."""
        return self._running_x_mean

    @property
    def running_x_std(self):
        """Per-channel standard deviation of the last normalized training batch."""
        return self._running_x_std

    @property
    def running_mu_mean(self):
        """Per-dimension mean of the latent means in the last training batch."""
        return self._running_mu_mean

    @property
    def running_mu_std(self):
        """Per-dimension standard deviation of the latent means in the last training batch."""
        return self._running_mu_std

    def set_normalizer(self, normalizer: Normalizer):
        """Set the input normalizer.

        Args:
            normalizer: ``Normalizer`` with ``x_shape == in_shape`` and
                ``axis == -3``.
        """
        assert normalizer._x_shape == self.in_shape, (
            f"CNN VAE '{self.name}' Error: Normalizer shape {normalizer._x_shape} "
            f"does not match VAE input shape {self.in_shape}."
        )
        assert normalizer.axis == -3, (
            f"CNN VAE '{self.name}' Error: Normalizer axis {normalizer.axis} "
            f"does not match VAE input axis -3."
        )
        self.normalizer = normalizer

    def reparameterize(self, mu, logvar):
        """Sample ``mu + exp(0.5 * logvar) * eps`` with ``eps ~ N(0, I)``."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x, return_x_norm=False):
        """Encode images to the latent mean and log-variance.

        Args:
            x: Images ``[..., C, H, W]`` with any number of leading dimensions.
            return_x_norm: Whether to also return the normalized input.

        Returns:
            ``(mu, logvar)``, each ``[..., latent_dim]``, followed by the
            normalized input flattened to ``[N, C, H, W]`` if ``return_x_norm``
            is set. ``logvar`` is zero for deterministic latents.
        """
        # Flatten the leading batch dimensions.
        *batch_dims, channels, height, width = x.shape
        x_flat = x.reshape(-1, channels, height, width)

        # Normalize x and encode to z.
        x_norm = self.normalizer.normalize(x_flat)
        z = self.encoder(x_norm)

        # Project to mu and logvar.
        if self.use_reparameterize:
            mu, logvar = torch.chunk(z, 2, dim=-1)
        else:
            mu = z
            logvar = torch.zeros_like(mu)

        # Apply spherical latent if needed.
        if self.use_spherical_latent:
            mu = F.normalize(mu, p=2, dim=-1)
            logvar = torch.zeros_like(mu)

        # Change back to original shape.
        mu = mu.reshape(*batch_dims, -1)
        logvar = logvar.reshape(*batch_dims, -1)

        if return_x_norm:
            return mu, logvar, x_norm
        return mu, logvar

    def decode(self, z):
        """Decode latents to images in the data domain.

        Args:
            z: Latents ``[..., latent_dim]``.

        Returns:
            Images ``[..., C, H, W]``.
        """
        # Flatten the leading batch dimensions.
        *batch_dims, latent_dim = z.shape
        z_flat = z.reshape(-1, latent_dim)

        # Decode to input space.
        x = self.decoder(z_flat)

        # Squash x and denormalize.
        x = self.normalizer.denormalize(x)
        _, channels, height, width = x.shape

        # Change back to original shape.
        return x.reshape(*batch_dims, channels, height, width)

    def forward(self, x):
        """Encode, sample (if reparameterized) and decode a batch.

        Records the running statistics in training mode.

        Args:
            x: Images ``[..., C, H, W]``.

        Returns:
            Dictionary with the latent ``z``, the input ``x``, the reconstruction
            ``x_recon``, and ``mu`` and ``logvar``.
        """
        # Encode through the encoder.
        mu, logvar, x_norm = self.encode(x, return_x_norm=True)

        # Track normalized x mean and std to verify normalization.
        if self.training:
            dims = [i for i in range(len(x.shape) - 3)] + [-2, -1]
            self._running_x_mean = x_norm.mean(dim=dims)
            self._running_x_std = x_norm.std(dim=dims)

        z = self.reparameterize(mu, logvar) if self.use_reparameterize else mu
        x_recon = self.decode(z)

        # Track the mu mean and std.
        if self.training:
            dims = [i for i in range(len(mu.shape) - 1)]
            self._running_mu_mean = mu.mean(dim=dims)
            self._running_mu_std = mu.std(dim=dims)

        return {
            "z": z,
            "x": x,
            "x_recon": x_recon,
            "mu": mu,
            "logvar": logvar,
        }

    def get_recon_loss(self, x, x_recon, loss_type="l1", loss_param=None, x_no_squash=None):
        """Reconstruction loss on normalized images.

        Args:
            x: Target images.
            x_recon: Reconstructed images.
            loss_type: ``"l1"``/``"mae"``, ``"l2"``/``"mse"`` or ``"smooth_l1"``.
            loss_param: Extra keyword arguments for the loss function.
            x_no_squash: Unused. Accepted for the ``DictAutoencoder`` interface.

        Returns:
            Scalar loss.

        Raises:
            ValueError: If ``loss_type`` is not supported.
        """
        del x_no_squash
        x = self.normalizer.normalize(x)
        x_recon = self.normalizer.normalize(x_recon)
        loss_param = {} if loss_param is None else loss_param

        if loss_type in ("mse", "l2"):
            return F.mse_loss(x_recon, x, **loss_param)
        if loss_type in ("mae", "l1"):
            return F.l1_loss(x_recon, x, **loss_param)
        if loss_type == "smooth_l1":
            return F.smooth_l1_loss(x_recon, x, **loss_param)
        raise ValueError(f"Unsupported Loss function: {loss_type}")

    def get_kld_loss(self, mu, logvar, x):
        """KL divergence to the standard normal prior.

        Args:
            mu: Latent means.
            logvar: Latent log-variances.
            x: Input batch. The divergence is divided by its number of elements.

        Returns:
            Scalar loss, or zero if the latent is deterministic.
        """
        if not self.use_reparameterize:
            return torch.tensor(0.0, device=mu.device)

        loss_kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        loss_kld /= torch.numel(x)
        return loss_kld

