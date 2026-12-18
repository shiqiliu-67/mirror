"""The ExSym symmetry: image and action rotations, and the EBC-ExSym policy built on them.

Element ``i`` of C_n turns the image by ``theta_i = 360 * i / n`` degrees
counterclockwise on screen and the planar action by ``+theta_i``. In the
robosuite tasks this matches the data: turning the scene by ``+theta`` turns
the camera image like ``GridRotate(+theta)`` and the scripted controller's
planar action by ``+theta``. The frame-averaged policy must be equivariant in
the same direction.
"""

import math

import pytest
import torch
import torch.nn as nn

from mirror.networks.group_generator import CyclicGroup
from mirror.policies.frame_average import FrameAveragePolicy
from mirror.symmetry.extractors.exsym import (
    ActionExSymCompatibilityConstructor,
    ActionExSymConstructor,
    ActionExSymInverter,
    GridRotate,
    ObsExSymExtractor,
)

CPU = torch.device("cpu")
ORDERS = (2, 4, 8, 16)


def rotation(deg):
    a = math.radians(deg)
    return torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def test_grid_rotate_turns_images_counterclockwise():
    image = torch.zeros(1, 1, 33, 33)
    image[0, 0, 16, 28] = 1.0  # right of the centre
    rotated = GridRotate(90.0, mode="nearest")(image)
    row, col = divmod(int(rotated.argmax()), 33)
    assert (row, col) == (4, 16)  # above the centre


@pytest.mark.parametrize("n", ORDERS)
def test_constructor_rotates_the_planar_action_with_the_image(n):
    action = torch.tensor([[1.0, 0.0, 0.5], [0.3, -0.7, -0.2]])
    actions = ActionExSymConstructor(CyclicGroup(n), device=CPU, include_trivial_features=True)(action)
    for i in range(n):
        expected = action[:, :2] @ rotation(360.0 * i / n).T
        torch.testing.assert_close(actions[f"action_{i}"][:, :2], expected, atol=1e-6, rtol=0)
        torch.testing.assert_close(actions[f"action_{i}"][:, 2:], action[:, 2:])


@pytest.mark.parametrize("n", ORDERS)
def test_inverter_undoes_the_constructor(n):
    group = CyclicGroup(n)
    action = torch.randn(6, 4)
    actions = ActionExSymConstructor(group, device=CPU, include_trivial_features=True)(action)
    back = ActionExSymInverter(group, include_trivial_features=True)(actions)
    for i in range(n):
        torch.testing.assert_close(back[f"action_{i}"], action, atol=1e-6, rtol=0)


@pytest.mark.parametrize("n", ORDERS)
def test_compatibility_constructor_uses_the_same_action(n):
    group = CyclicGroup(n)
    action = torch.randn(3, 4)
    single = ActionExSymConstructor(group, device=CPU, include_trivial_features=True)(action)
    h_g, hg = ActionExSymCompatibilityConstructor(group, device=CPU, include_trivial_features=True)(action)
    for i in range(n):
        for j in range(n):
            torch.testing.assert_close(hg[f"action_{i}_{j}"], single[f"action_{(i + j) % n}"], atol=1e-5, rtol=0)
            torch.testing.assert_close(h_g[f"action_{i}_{j}"], hg[f"action_{i}_{j}"], atol=1e-5, rtol=0)


class StubBackbone(nn.Module):
    """A fixed random image feature; frame averaging is equivariant for any backbone."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 16))

    def forward(self, obs_raw):
        return self.net(obs_raw["agentview_image"] / 255.0 - 0.5)


@pytest.mark.parametrize("n", ORDERS)
def test_ebc_exsym_policy_is_equivariant_in_the_constructor_direction(n):
    """pi(g . image) = g . pi(image), with the policy built as in mirror.train_policy."""
    torch.manual_seed(n)
    group = CyclicGroup(n)
    extractor = ObsExSymExtractor(backbone=StubBackbone(), generator=group, device=CPU)
    policy = FrameAveragePolicy(obs_feature_dim=16, action_dim=4, action_inverter=ActionExSymInverter(generator=group))
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.normal_(0, 0.3)
    constructor = ActionExSymConstructor(group, device=CPU, include_trivial_features=True)

    images = torch.rand(16, 3, 32, 32) * 255
    # Elements whose image rotation is exact on the pixel grid: multiples of 90 degrees.
    elements = [i for i in range(1, n) if (360 * i) % (n * 90) == 0]
    with torch.inference_mode():
        mu, _ = policy(extractor({"agentview_image": images}))
        assert mu[:, :2].norm(dim=1).mean() > 0.05  # the check is not trivially satisfied
        for i in elements:
            rotated = GridRotate(360.0 * i / n)(images)
            mu_rotated, _ = policy(extractor({"agentview_image": rotated}))
            torch.testing.assert_close(mu_rotated, constructor(mu)[f"action_{i}"], atol=1e-4, rtol=0)
