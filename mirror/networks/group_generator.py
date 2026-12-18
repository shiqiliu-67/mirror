"""Fixed two-dimensional group representations: O(2), SO(2), and the cyclic group C_n.

A group acts on tensors whose last dimension is 2 (blocks of a latent
vector). Elements are represented by batches of ``2 x 2`` orthogonal matrices
``g``, and a block ``x`` (a row vector) is mapped to ``x @ g``. The groups have
no trainable parameters.
"""

import math

import torch
import torch.nn as nn


class O2Group(nn.Module):
    """The orthogonal group O(2) of rotations and reflections.

    Base class of the other groups. Rotation angles are drawn from
    ``dist`` and reflections with probability 1/2.
    """

    def __init__(self, dist="normal", scale=1.0):
        """Initialize the group.

        Args:
            dist: Distribution of sampled angles: ``"normal"`` (standard
                deviation ``scale``) or ``"uniform"`` (on ``[-scale, scale]``).
            scale: Scale of the angle distribution, in radians.
        """
        super().__init__()
        self.dist = dist
        self.scale = scale

    @property
    def group_type(self):
        """Short name of the group."""
        return "o2"

    def sample_theta(self, batch_size, device, dtype=torch.float32):
        """Sample ``batch_size`` rotation angles in radians.

        Raises:
            ValueError: If ``dist`` is not supported.
        """
        if self.dist == "normal":
            return torch.randn(batch_size, device=device, dtype=dtype) * self.scale
        if self.dist == "uniform":
            return (torch.rand(batch_size, device=device, dtype=dtype) * 2 - 1) * self.scale
        raise ValueError(f"Distribution '{self.dist}' not supported")

    def sample_reflection(self, batch_size, device, dtype=torch.float32):
        """Sample ``batch_size`` signs: ``-1`` (reflection) or ``+1``, each with probability 1/2."""
        reflection = torch.empty(batch_size, device=device, dtype=dtype).bernoulli_()
        return reflection.mul_(2).sub_(1)

    def build_g_matrices(self, theta, reflection):
        """Build group matrices from angles and reflection signs.

        Args:
            theta: Rotation angles of shape ``(B,)``.
            reflection: Signs of shape ``(B,)``; ``-1`` flips the second row.

        Returns:
            Matrices of shape ``(B, 2, 2)``.
        """
        batch_size = theta.shape[0]
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)

        g_matrices = torch.zeros(batch_size, 2, 2, device=theta.device, dtype=theta.dtype)
        g_matrices[:, 0, 0] = cos_theta
        g_matrices[:, 0, 1] = -sin_theta
        g_matrices[:, 1, 0] = reflection * sin_theta
        g_matrices[:, 1, 1] = reflection * cos_theta
        return g_matrices

    def get_g_inverse(self, g_matrices):
        """Return the inverses of orthogonal group matrices (their transposes)."""
        return g_matrices.transpose(-1, -2)

    def sample_g_matrices(self, batch_size, device, dtype=torch.float32):
        """Sample ``batch_size`` random group elements as ``(B, 2, 2)`` matrices."""
        theta = self.sample_theta(batch_size, device, dtype=dtype)
        reflection = self.sample_reflection(batch_size, device, dtype=dtype)
        return self.build_g_matrices(theta, reflection)

    def forward(self, x, g_matrices):
        """Apply one group element per batch item to every 2D block of ``x``.

        Args:
            x: Tensor of shape ``(B, ..., 2)``.
            g_matrices: Group matrices of shape ``(B, 2, 2)``.

        Returns:
            Transformed tensor with the shape of ``x``.
        """
        assert x.shape[-1] == 2, "Last dimension must be 2"

        batch_size, *shape = x.shape
        x_flat = x.reshape(batch_size, -1, 2)
        # Points are stored as row vectors here, so we right-multiply by g.
        x_transformed = torch.bmm(x_flat, g_matrices)
        return x_transformed.reshape(batch_size, *shape)


class SO2Group(O2Group):
    """The rotation group SO(2) (no reflections).

    MIRROR trains with this group: random rotation angles are drawn at each
    training step.
    """

    def __init__(self, dist="normal", scale=math.pi):
        """Initialize the group.

        Args:
            dist: Distribution of sampled angles, ``"normal"`` or
                ``"uniform"``.
            scale: Scale of the angle distribution, in radians.
        """
        super().__init__(dist=dist, scale=scale)

    @property
    def group_type(self):
        """Short name of the group."""
        return "so2"

    def sample_reflection(self, batch_size, device, dtype=torch.float32):
        """Return ``+1`` signs: SO(2) has no reflections."""
        return torch.ones(batch_size, device=device, dtype=dtype)

    @property
    def order(self):
        """Not defined: SO(2) is infinite, so this raises ``NotImplementedError``."""
        raise NotImplementedError("SO2Group has infinite order.")


class CyclicGroup(SO2Group):
    """The cyclic group C_n of rotations by multiples of ``2 * pi / n``.

    Used to evaluate symmetries and for frame averaging, where its elements
    are enumerated with :meth:`get_g_matrices`.
    """

    def __init__(self, n):
        """Initialize the group.

        Args:
            n: Order of the group.

        Raises:
            ValueError: If ``n < 1``.
        """
        super().__init__(dist="uniform", scale=None)
        if n < 1:
            raise ValueError("Order n must be >= 1.")
        self.n = n

    @property
    def group_type(self):
        """Short name of the group."""
        return "cyclic"

    @property
    def order(self):
        """Number of group elements."""
        return self.n

    def sample_theta(self, batch_size, device, dtype=torch.float32):
        """Sample ``batch_size`` angles ``2 * pi * k / n`` with uniformly drawn ``k``.

        Raises:
            ValueError: If ``dist`` is not supported.
        """
        if self.dist == "uniform":
            indices = torch.randint(self.n, (batch_size,), device=device)
        elif self.dist == "normal":
            indices = torch.round(torch.randn(batch_size, device=device) * self.scale).long() % self.n
        else:
            raise ValueError(f"Distribution '{self.dist}' not supported.")

        return 2 * torch.pi * indices.to(dtype=dtype) / self.n

    def get_g_matrices(self, batch_size, idx, device, dtype=torch.float32):
        """Return the matrix of element ``idx`` (rotation by ``2 * pi * idx / n``), repeated.

        Args:
            batch_size: Number of copies.
            idx: Element index in ``[0, n)``.
            device: Torch device of the result.
            dtype: Data type of the result.

        Returns:
            Matrices of shape ``(batch_size, 2, 2)``.
        """
        assert 0 <= idx < self.n
        theta = torch.full((batch_size,), 2 * math.pi * idx / self.n, device=device, dtype=dtype)
        reflection = self.sample_reflection(batch_size, device, dtype=dtype)
        return self.build_g_matrices(theta, reflection)

    def get_idx_name(self, idx):
        """Return a label such as ``"Angle=90.00"`` for element ``idx`` (angle in degrees)."""
        angle = 360 * idx / self.n
        return f"Angle={angle:.2f}"
