"""Hammer object used by the Hammer Lifting task."""

import numpy as np

from robosuite.models.objects import HammerObject as RobosuiteHammerObject


class HammerObject(RobosuiteHammerObject):
    """robosuite's ``HammerObject`` with a fixed initial orientation.

    robosuite flips the hammer head to a random side every time the object is
    placed. This task always starts from the same orientation; the task yaw is
    applied when the environment resets.
    """

    @property
    def init_quat(self):
        """Initial orientation as an ``(x, y, z, w)`` quaternion."""
        return np.array([0.5, -0.5, 0.5, -0.5])
