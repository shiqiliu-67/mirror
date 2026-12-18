"""Container that holds one autoencoder per observation mode."""

import torch
import torch.nn as nn


class DictAutoencoder(nn.Module):
    """Autoencoders of several observation modes with one concatenated latent.

    The latents are concatenated in the order of ``autoencoders``. The loss and
    statistics helpers return dictionaries keyed by observation mode.
    """

    def __init__(self, autoencoders):
        """Initialize the container.

        Args:
            autoencoders: Mapping from observation mode to autoencoder (``CNNAutoencoder``
                or ``MLPAutoencoder``).
        """
        super().__init__()
        self.autoencoders = nn.ModuleDict(autoencoders)
        self.observation_modes = list(self.autoencoders.keys())
        self.latent_dim = sum(autoencoder.latent_dim for autoencoder in self.autoencoders.values())

    def set_normalizer(self, key, normalizer):
        """Set the input normalizer of one observation mode.

        Args:
            key: Observation mode.
            normalizer: ``Normalizer`` of that mode.
        """
        self.autoencoders[key].set_normalizer(normalizer)

    def encode(self, x_dict):
        """Encode every mode and concatenate the latents.

        Args:
            x_dict: Mapping from observation mode to its input batch.

        Returns:
            Concatenated ``(mu, logvar)``.
        """
        total_mu = []
        total_logvar = []

        for key, autoencoder in self.autoencoders.items():
            mu, logvar = autoencoder.encode(x_dict[key])
            assert mu.shape[-1] == autoencoder.latent_dim, (
                f"mu dim {mu.shape[-1]} != {autoencoder.latent_dim} for key '{key}'"
            )
            total_mu.append(mu)
            total_logvar.append(logvar)

        return torch.cat(total_mu, dim=-1), torch.cat(total_logvar, dim=-1)

    def decode(self, total_z):
        """Split a concatenated latent and decode every mode.

        Args:
            total_z: Concatenated latents ``[..., latent_dim]``.

        Returns:
            Mapping from observation mode to its reconstruction.
        """
        start_idx = 0
        x_dict = {}

        for key, autoencoder in self.autoencoders.items():
            end_idx = start_idx + autoencoder.latent_dim
            x_dict[key] = autoencoder.decode(total_z[..., start_idx:end_idx])
            start_idx = end_idx

        return x_dict

    def forward(self, x_dict):
        """Run every autoencoder on its mode.

        Args:
            x_dict: Mapping from observation mode to its input batch.

        Returns:
            Dictionary of the autoencoder outputs, keyed first by output name
            (``z``, ``x``, ``x_recon``, ``mu``, ``logvar``) and then by mode,
            plus the concatenated ``z_cat``, ``mu_cat`` and ``logvar_cat``.
        """
        output_dict = {}
        for key, autoencoder in self.autoencoders.items():
            autoencoder_output = autoencoder(x_dict[key])
            for sub_key, value in autoencoder_output.items():
                if sub_key not in output_dict:
                    output_dict[sub_key] = {}
                output_dict[sub_key][key] = value

        # Concatenate the per-mode latents.
        output_dict["z_cat"] = torch.cat(list(output_dict["z"].values()), dim=-1)
        output_dict["mu_cat"] = torch.cat(list(output_dict["mu"].values()), dim=-1)
        output_dict["logvar_cat"] = torch.cat(list(output_dict["logvar"].values()), dim=-1)
        return output_dict

    def get_recon_loss(self, x, x_recon, x_no_squash=None):
        """Reconstruction loss of every mode.

        Args:
            x: Mapping from mode to targets.
            x_recon: Mapping from mode to reconstructions.
            x_no_squash: Optional mapping passed on to the autoencoders.

        Returns:
            Mapping from mode to scalar loss.
        """
        losses = {}
        for key, autoencoder in self.autoencoders.items():
            if x_no_squash is None:
                losses[key] = autoencoder.get_recon_loss(x=x[key], x_recon=x_recon[key])
            else:
                losses[key] = autoencoder.get_recon_loss(
                    x=x[key],
                    x_recon=x_recon[key],
                    x_no_squash=x_no_squash[key],
                )
        return losses

    def get_kld_loss(self, mu, logvar, x):
        """KL divergence of every mode.

        Args:
            mu: Mapping from mode to latent means.
            logvar: Mapping from mode to latent log-variances.
            x: Mapping from mode to input batches.

        Returns:
            Mapping from mode to scalar loss.
        """
        return {
            key: autoencoder.get_kld_loss(mu=mu[key], logvar=logvar[key], x=x[key])
            for key, autoencoder in self.autoencoders.items()
        }

    def get_last_layer(self):
        """Return the last decoder-layer weight of every mode."""
        return {key: autoencoder.get_last_layer() for key, autoencoder in self.autoencoders.items()}

    @property
    def use_reparameterize(self):
        """Whether the autoencoders sample their latents.

        Raises:
            RuntimeError: If the autoencoders disagree.
        """
        values = [autoencoder.use_reparameterize for autoencoder in self.autoencoders.values()]
        if all(values):
            return True
        if not any(values):
            return False
        raise RuntimeError("Inconsistent reparameterization settings among sub-VAEs.")

    @property
    def use_spherical_latent(self):
        """Whether the autoencoders use spherical latents.

        Raises:
            RuntimeError: If the autoencoders disagree.
        """
        values = [autoencoder.use_spherical_latent for autoencoder in self.autoencoders.values()]
        if all(values):
            return True
        if not any(values):
            return False
        raise RuntimeError("Inconsistent spherical latent settings among sub-VAEs.")

    @property
    def running_x_mean(self):
        """Per-mode ``running_x_mean`` of the autoencoders."""
        return {key: autoencoder.running_x_mean for key, autoencoder in self.autoencoders.items()}

    @property
    def running_x_std(self):
        """Per-mode ``running_x_std`` of the autoencoders."""
        return {key: autoencoder.running_x_std for key, autoencoder in self.autoencoders.items()}

    @property
    def running_mu_mean(self):
        """Per-mode ``running_mu_mean`` of the autoencoders."""
        return {key: autoencoder.running_mu_mean for key, autoencoder in self.autoencoders.items()}

    @property
    def running_mu_std(self):
        """Per-mode ``running_mu_std`` of the autoencoders."""
        return {key: autoencoder.running_mu_std for key, autoencoder in self.autoencoders.items()}
