# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].
#
# Derived from MimicGen (https://github.com/NVlabs/mimicgen,
# mimicgen/models/robosuite/objects/xml_objects.py) and modified by the MIRROR
# authors (2025-2026). Distributed under the NVIDIA Source Code License
# (non-commercial use only); full text: licenses/LICENSE-NVIDIA-MimicGen.txt.
# The MIT License in the repository root does not apply to this file.

"""Drawer object (MJCF model) used by the Drawer Opening and Drawer Closing tasks."""

import os
import numpy as np

from robosuite.models.objects import MujocoXMLObject

XML_ASSETS_BASE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


class DrawerObject(MujocoXMLObject):
    """
    Custom version of cabinet object that differs from BUDs. It has manually specified top, bottom, and horizontal sites,
    a slightly different material for the handle, and changed the group for the cabinet geoms from 1 to 0 because
    robosuite v1.4 enforces that geom groups with 0 participate in physics and 1 do not.
    """
    def __init__(
            self,
            name,
            joints=None):
        """Load the drawer from ``assets/drawer.xml``.

        Args:
            name: Object name.
            joints: Ignored; the drawer is a fixture without a free joint.
        """
        path_to_cabinet_xml = os.path.join(XML_ASSETS_BASE_PATH, "drawer.xml")
        super().__init__(path_to_cabinet_xml,
                         name=name, joints=None, obj_type="all", duplicate_collision_geoms=True)

    # NOTE: had to manually set these to get placement sampler working okay.
    @property
    def bottom_offset(self):
        """Offset from the object center to its bottom, used for placement."""
        return np.array([0, 0, -0.065])

    @property
    def top_offset(self):
        """Offset from the object center to its top, used for placement."""
        return np.array([0, 0, 0.065])

    @property
    def horizontal_radius(self):
        """Footprint radius used by the placement sampler."""
        return 0.15
