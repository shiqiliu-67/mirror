"""Group properties of the SO(2) and cyclic groups in mirror/networks/group_generator.py.

An element is a 2 x 2 matrix g that acts on row vectors as x -> x @ g. The
symmetry losses and scores rely on the rules checked here: the identity leaves
x unchanged, get_g_inverse undoes g, and acting with g and then with h equals
acting with g @ h (the trainer's hg = bmm(g, h)).
"""

import math

import pytest
import torch
from torch.testing import assert_close

from mirror.networks.group_generator import CyclicGroup, SO2Group

CPU = torch.device("cpu")
DTYPE = torch.float64
ORDERS = (1, 2, 3, 4, 8, 16, 256)


def close(actual, expected, atol=1e-12):
    assert_close(actual, expected, rtol=0.0, atol=atol)


@pytest.fixture(autouse=True)
def seeded():
    torch.manual_seed(0)


def elements(group):
    """All elements of a cyclic group as an (n, 2, 2) tensor; element i rotates by 2*pi*i/n."""
    return torch.cat([group.get_g_matrices(1, i, CPU, dtype=DTYPE) for i in range(group.order)])


def identity(batch):
    return torch.eye(2, dtype=DTYPE).expand(batch, 2, 2)


def rotation(theta):
    """SO(2) elements for the angles theta, built by SO2Group."""
    theta = torch.as_tensor(theta, dtype=DTYPE)
    return SO2Group().build_g_matrices(theta, torch.ones_like(theta))


def max_distance_to_nearest(points, candidates):
    """For each matrix in points, the max-abs distance to the nearest matrix in candidates."""
    distances = (points[:, None] - candidates[None]).abs().amax(dim=(-1, -2))
    return distances.min(dim=1).values


# ----------------------------- Cyclic group C_n ------------------------------


@pytest.mark.parametrize("n", ORDERS)
def test_cyclic_identity(n):
    group = CyclicGroup(n)
    e = group.get_g_matrices(5, 0, CPU, dtype=DTYPE)
    assert torch.equal(e, identity(5))
    x = torch.randn(5, 3, 2, dtype=DTYPE)
    assert torch.equal(group(x, e), x)
    # The identity score is stored under the name of element 0.
    assert group.get_idx_name(0) == "Angle=0.00"


@pytest.mark.parametrize("n", ORDERS)
def test_cyclic_elements_are_rotations(n):
    g = elements(CyclicGroup(n))
    close(g @ g.transpose(-1, -2), identity(n))
    close(torch.linalg.det(g), torch.ones(n, dtype=DTYPE))
    close(g, rotation(2 * math.pi * torch.arange(n, dtype=DTYPE) / n))


@pytest.mark.parametrize("n", ORDERS)
def test_cyclic_inverse(n):
    group = CyclicGroup(n)
    g = elements(group)
    g_inv = group.get_g_inverse(g)
    close(g_inv @ g, identity(n))
    close(g @ g_inv, identity(n))
    # The inverse of element i is element -i mod n.
    close(g_inv, g[-torch.arange(n) % n])
    x = torch.randn(n, 4, 2, dtype=DTYPE)
    close(group(group(x, g), g_inv), x)


@pytest.mark.parametrize("n", ORDERS)
def test_cyclic_composition(n):
    group = CyclicGroup(n)
    g = elements(group)
    index = torch.arange(n)
    # Closure: g_i @ g_j = g_(i+j mod n).
    close(torch.einsum("iab,jbc->ijac", g, g), g[(index[:, None] + index[None, :]) % n], atol=1e-10)
    # Acting with g_i and then g_j equals acting with g_i @ g_j.
    i, j = torch.randint(n, (64,)), torch.randint(n, (64,))
    x = torch.randn(64, 5, 2, dtype=DTYPE)
    close(group(group(x, g[i]), g[j]), group(x, torch.bmm(g[i], g[j])))


@pytest.mark.parametrize("n", ORDERS)
def test_cyclic_group_is_generated_by_element_one(n):
    g = elements(CyclicGroup(n))
    power = identity(1)[0]
    for k in range(n):
        close(power, g[k], atol=1e-10)  # g_1^k = g_k
        power = power @ g[1 % n]
    close(power, identity(1)[0], atol=1e-10)  # g_1^n = e
    distances = (g[:, None] - g[None]).abs().amax(dim=(-1, -2))
    distances.fill_diagonal_(math.inf)
    assert distances.min() > 1e-3, "two elements of C_n coincide"


@pytest.mark.parametrize("n", ORDERS)
def test_cyclic_sampling_returns_group_elements(n):
    group = CyclicGroup(n)
    k = group.sample_theta(512, CPU, dtype=DTYPE) * n / (2 * math.pi)
    close(k, k.round(), atol=1e-9)
    assert ((k.round() >= 0) & (k.round() < n)).all()
    sampled = group.sample_g_matrices(512, CPU, dtype=DTYPE)
    assert max_distance_to_nearest(sampled, elements(group)).max() < 1e-12


@pytest.mark.parametrize("n", ORDERS)
def test_cyclic_order_and_element_names(n):
    group = CyclicGroup(n)
    assert group.order == n
    assert group.group_type == "cyclic"
    names = [group.get_idx_name(i) for i in range(n)]
    assert len(set(names)) == n
    if n % 4 == 0:
        assert names[n // 4] == "Angle=90.00"


def test_cyclic_rejects_bad_orders_and_indices():
    with pytest.raises(ValueError):
        CyclicGroup(0)
    group = CyclicGroup(4)
    for idx in (-1, 4):
        with pytest.raises(AssertionError):
            group.get_g_matrices(1, idx, CPU)


def test_cyclic_default_dtype_and_batch():
    group = CyclicGroup(8)
    g = group.get_g_matrices(7, 3, CPU)
    assert g.shape == (7, 2, 2) and g.dtype == torch.float32
    assert torch.equal(g, g[:1].expand(7, 2, 2))
    assert group.sample_g_matrices(5, CPU).dtype == torch.float32


# ----------------------------- SO(2) ----------------------------------------


def test_so2_identity_inverse_and_composition():
    group = SO2Group()
    theta1 = 10 * torch.randn(256, dtype=DTYPE)  # includes angles beyond +-2*pi
    theta2 = 10 * torch.randn(256, dtype=DTYPE)
    g, h = rotation(theta1), rotation(theta2)
    close(rotation(torch.zeros(256)), identity(256))
    close(group.get_g_inverse(g), rotation(-theta1))
    close(group.get_g_inverse(g) @ g, identity(256))
    close(g @ h, rotation(theta1 + theta2), atol=1e-10)

    x = torch.randn(256, 3, 2, dtype=DTYPE)
    close(group(x, identity(256)), x)
    close(group(group(x, g), group.get_g_inverse(g)), x)
    close(group(group(x, g), h), group(x, torch.bmm(g, h)))


def test_so2_samples_rotations_only():
    group = SO2Group()
    g = group.sample_g_matrices(4096, CPU, dtype=DTYPE)
    close(g @ g.transpose(-1, -2), identity(4096))
    close(torch.linalg.det(g), torch.ones(4096, dtype=DTYPE))
    assert torch.equal(group.sample_reflection(16, CPU, dtype=DTYPE), torch.ones(16, dtype=DTYPE))
    assert group.group_type == "so2"
    with pytest.raises(NotImplementedError):
        group.order


def test_so2_angle_distributions():
    # The default is the training distribution: group_train.param is null in
    # the configs, so theta ~ N(0, pi^2).
    group = SO2Group()
    assert (group.dist, group.scale) == ("normal", math.pi)
    theta = group.sample_theta(100_000, CPU, dtype=DTYPE)
    assert abs(theta.std().item() / math.pi - 1) < 0.02
    theta = SO2Group(dist="uniform", scale=0.5).sample_theta(4096, CPU, dtype=DTYPE)
    assert theta.abs().max() <= 0.5
    with pytest.raises(ValueError):
        SO2Group(dist="cauchy").sample_theta(1, CPU)


# ----------------------------- Group action ---------------------------------


@pytest.mark.parametrize("shape", [(6, 2), (6, 3, 2), (6, 3, 4, 2)])
def test_action_right_multiplies_row_vectors(shape):
    group = SO2Group()
    g = group.sample_g_matrices(shape[0], CPU, dtype=DTYPE)
    x = torch.randn(*shape, dtype=DTYPE)
    y = group(x, g)
    assert y.shape == x.shape
    close(y, torch.einsum("b...i,bij->b...j", x, g))


def test_action_of_a_quarter_turn():
    # Pins the convention: element 1 of C4 maps the row vector [1, 0] to [0, -1].
    group = CyclicGroup(4)
    g = group.get_g_matrices(1, 1, CPU, dtype=DTYPE)
    close(g[0], torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=DTYPE))
    close(group(torch.tensor([[1.0, 0.0]], dtype=DTYPE), g), torch.tensor([[0.0, -1.0]], dtype=DTYPE))


def test_action_needs_two_dimensional_blocks():
    with pytest.raises(AssertionError):
        SO2Group()(torch.zeros(2, 3), torch.eye(2).expand(2, 2, 2))
