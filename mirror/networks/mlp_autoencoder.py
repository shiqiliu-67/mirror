"""MLP autoencoder for vector inputs."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mirror.networks.blocks import Normalizer, ResidualMLP, init_residual_net


class MLPAutoencoder(nn.Module):
    """MLP autoencoder for vectors, such as the observation features and actions of stage 2.

    The encoder and decoder are ``ResidualMLP`` networks. Inputs are normalized
    with the ``Normalizer`` given to ``set_normalizer`` and decoder outputs are
    denormalized. With ``use_spherical_latent`` the latent is projected onto the
    unit sphere and the model is deterministic; otherwise ``use_reparameterize``
    makes it a Gaussian VAE.
    """
    def __init__(
        self,
        name,
        in_dim,
        latent_dim,
        encoder_hidden_dim=64,
        decoder_hidden_dim=64,
        encoder_layers=1,
        decoder_layers=1,
        encoder_expansion_factor=1,
        decoder_expansion_factor=1,
        activation_cls="ReLU",
        activation_args=None,
        encoder_normalization="batch",
        decoder_normalization="none",
        encoder_spectral_norm=False,
        decoder_spectral_norm=False,
        loss_func="mse",
        use_reparameterize=True,
        use_spherical_latent=False,
        use_residual=True,
        use_orthogonal=False,
        spherical_input=False,
    ):
        """Initialize the autoencoder.

        Args:
            name: Name used in error messages.
            in_dim: Input dimension.
            latent_dim: Latent dimension.
            encoder_hidden_dim: Width of the encoder.
            decoder_hidden_dim: Width of the decoder.
            encoder_layers: Residual blocks in the encoder.
            decoder_layers: Residual blocks in the decoder.
            encoder_expansion_factor: Width multiplier inside the encoder blocks.
            decoder_expansion_factor: Width multiplier inside the decoder blocks.
            activation_cls: Name of a ``torch.nn`` activation class, for example
                ``"ReLU"``.
            activation_args: Positional arguments of the activation.
            encoder_normalization: Normalization of the encoder blocks (see
                ``get_normalization_1d``).
            decoder_normalization: Normalization of the decoder blocks.
            encoder_spectral_norm: Whether to apply spectral normalization in the
                encoder.
            decoder_spectral_norm: Whether to apply spectral normalization in the
                decoder.
            loss_func: Reconstruction loss: ``"mse"``/``"l2"`` or ``"l1"`` on
                normalized inputs, or ``"mae"`` on unnormalized inputs.
            use_reparameterize: Whether to sample the latent with the
                reparameterization trick. Ignored with spherical latents.
            use_spherical_latent: Whether to project the latent onto the unit
                sphere.
            use_residual: Whether the residual blocks use skip connections.
            use_orthogonal: Whether to parametrize the final linear layer of the
                encoder as orthogonal.
            spherical_input: Whether the inputs lie on the unit sphere. Inputs are
                checked and reconstructions are projected onto the sphere.
        """
        super().__init__()
        self.name = name
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.loss_func = loss_func.lower()
        self.use_reparameterize = use_reparameterize
        self.use_spherical_latent = use_spherical_latent
        self.spherical_input = spherical_input
        self.normalizer = None

        if self.use_spherical_latent:
            # Spherical latents are deterministic.
            self.use_reparameterize = False

        # Resolve activation class and its arguments.
        activation_cls = getattr(nn, activation_cls)
        activation_args = [] if activation_args is None else activation_args

        # Encoder: maps input to hidden representation.
        self.encoder = ResidualMLP(
            in_dim=in_dim,
            out_dim=2 * latent_dim if self.use_reparameterize else latent_dim,
            hidden_dim=encoder_hidden_dim,
            num_layers=encoder_layers,
            expansion_factor=encoder_expansion_factor,
            activation_cls=activation_cls,
            activation_args=activation_args,
            normalization=encoder_normalization,
            use_residual=use_residual,
            use_spectral_norm=encoder_spectral_norm,
            use_orthogonal=use_orthogonal,
        )

        # Decoder: maps latent code back to input space.
        self.decoder = ResidualMLP(
            in_dim=latent_dim,
            out_dim=in_dim,
            hidden_dim=decoder_hidden_dim,
            num_layers=decoder_layers,
            expansion_factor=decoder_expansion_factor,
            activation_cls=activation_cls,
            activation_args=activation_args,
            normalization=decoder_normalization,
            use_residual=use_residual,
            use_spectral_norm=decoder_spectral_norm,
        )

        # Initialize the networks.
        self.encoder.apply(init_residual_net(activation_cls()))
        self.decoder.apply(init_residual_net(activation_cls()))

        # Initialize the final layer of the encoder.
        last_layer = self.encoder.final_layer.fc
        with torch.no_grad():
            nn.init.xavier_normal_(last_layer.weight, 0.01)
            if last_layer.bias is not None:
                nn.init.constant_(last_layer.bias, 0.0)
                # Start log-variance small so the latent stays close to deterministic early on.
                if self.use_reparameterize:
                    nn.init.constant_(last_layer.bias[latent_dim:], -5.0)

        # Set running stats.
        self._running_x_mean = None
        self._running_x_std = None
        self._running_mu_mean = None
        self._running_mu_std = None

    def get_last_layer(self):
        """Return the weight of the last decoder layer."""
        return self.decoder.final_layer.fc.weight

    @property
    def running_x_mean(self):
        """Per-feature mean of the last normalized training batch."""
        return self._running_x_mean

    @property
    def running_x_std(self):
        """Per-feature standard deviation of the last normalized training batch."""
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
            normalizer: ``Normalizer`` with ``x_shape == (in_dim,)`` and
                ``axis == -1``. Its method must be ``"none"`` with
                ``spherical_input``.
        """
        assert normalizer._x_shape == (self.in_dim,), (
            f"MLP VAE '{self.name}' Error: Normalizer shape {normalizer._x_shape} "
            f"does not match VAE input shape {(self.in_dim,)}."
        )
        assert normalizer.axis == -1, (
            f"MLP VAE '{self.name}' Error: Normalizer axis {normalizer.axis} "
            f"does not match VAE input axis -1."
        )
        if self.spherical_input:
            assert normalizer.method == "none", (
                f"MLP VAE '{self.name}' Error: When using spherical input, normalizer "
                f"method must be 'none', but got '{normalizer.method}'."
            )
        self.normalizer = normalizer

    def reparameterize(self, mu, logvar):
        """Sample ``mu + exp(0.5 * logvar) * eps`` with ``eps ~ N(0, I)``."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x, return_x_norm=False):
        """Encode inputs to the latent mean and log-variance.

        Records the running statistics in training mode.

        Args:
            x: Inputs ``[..., in_dim]``.
            return_x_norm: Whether to also return the normalized input.

        Returns:
            ``(mu, logvar)``, each ``[..., latent_dim]``, followed by the
            normalized input if ``return_x_norm`` is set. ``logvar`` is zero for
            deterministic latents.
        """
        # Check that x lies on the unit sphere.
        if self.spherical_input:
            assert torch.allclose(
                x.norm(p=2, dim=-1),
                torch.ones_like(x.norm(p=2, dim=-1)),
            ), "Input x is not on the unit sphere, but spherical_input is set to True."

        # Normalize x and encode to 1-d feature.
        x_norm = self.normalizer.normalize(x)
        z = self.encoder(x_norm)

        # Project to mu and logvar.
        if self.use_reparameterize:
            mu, logvar = torch.chunk(z, 2, dim=-1)
        else:
            mu = z
            logvar = torch.zeros_like(mu)

        if self.use_spherical_latent:
            # Project the latent mean back to the sphere after the encoder.
            mu = F.normalize(mu, p=2, dim=-1)
            logvar = torch.zeros_like(mu)

        # Track normalized x mean and std to verify normalization.
        if self.training:
            dims = [i for i in range(len(x_norm.shape) - 1)]
            self._running_x_mean = x_norm.mean(dim=dims)
            self._running_x_std = x_norm.std(dim=dims)
            self._running_mu_mean = mu.mean(dim=dims)
            self._running_mu_std = mu.std(dim=dims)

        # Return normalized x if needed.
        if return_x_norm:
            return mu, logvar, x_norm
        return mu, logvar

    def decode(self, z):
        """Decode latents to inputs in the data domain.

        Args:
            z: Latents ``[..., latent_dim]``. With ``use_spherical_latent`` they
                must lie on the unit sphere.

        Returns:
            Reconstructions ``[..., in_dim]``.
        """
        # Check the latent for NaNs and, if spherical, for unit norm.
        assert not torch.isnan(z).any(), "Latent variable z contains NaN values."
        if self.use_spherical_latent:
            assert torch.allclose(
                z.norm(p=2, dim=-1),
                torch.ones_like(z.norm(p=2, dim=-1)),
            ), "Latent variable z is not on the unit sphere."

        # Decode and squash.
        x = self.decoder(z)

        # Denormalize x.
        x = self.normalizer.denormalize(x)

        # If spherical input is enabled, project back to the sphere.
        if self.spherical_input:
            x = F.normalize(x, p=2, dim=-1)
        return x

    def forward(self, x):
        """Encode, sample (if reparameterized) and decode a batch.

        Args:
            x: Inputs ``[..., in_dim]``.

        Returns:
            Dictionary with the latent ``z``, the input ``x``, the reconstruction
            ``x_recon``, and ``mu`` and ``logvar``.
        """
        # Encode through the encoder.
        mu, logvar, _ = self.encode(x, return_x_norm=True)

        # Reparameterize and decode through the decoder.
        z = self.reparameterize(mu, logvar) if self.use_reparameterize else mu
        x_recon = self.decode(z)
        return {
            "z": z,
            "x": x,
            "x_recon": x_recon,
            "mu": mu,
            "logvar": logvar,
        }

    def get_recon_loss(self, x, x_recon, x_no_squash=None):
        """Reconstruction loss of type ``loss_func``.

        Args:
            x: Targets.
            x_recon: Reconstructions.
            x_no_squash: Unused. Accepted for the ``DictAutoencoder`` interface.

        Returns:
            Scalar loss.

        Raises:
            ValueError: If ``loss_func`` is not supported.
        """
        del x_no_squash
        if self.loss_func in ("mse", "l2", "l1"):
            x = self.normalizer.normalize(x)
            x_recon = self.normalizer.normalize(x_recon)

        if self.loss_func in ("mse", "l2"):
            return F.mse_loss(x_recon, x, reduction="mean")
        if self.loss_func in ("mae", "l1"):
            return F.l1_loss(x_recon, x, reduction="mean")
        raise ValueError(f"Unsupported Loss function: {self.loss_func}")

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

