"""Camera placement helper for the robosuite tasks."""

import numpy as np


def extrinsic_from_lookat(camera_pos, target_pos, roll, up_world=np.array([0.0, 0.0, 1.0])):
    """Compute a world-to-camera extrinsic matrix from look-at parameters.

    Args:
        camera_pos: Camera center in world coordinates.
        target_pos: Target point the camera looks at.
        roll: Roll angle around the camera forward axis, in radians.
        up_world: World-space up direction used to define the camera basis.

    Returns:
        ``3 x 4`` world-to-camera extrinsic matrix ``[R | t]``.
    """
    camera_pos = np.asarray(camera_pos, dtype=float)
    target_pos = np.asarray(target_pos, dtype=float)
    up_world = np.asarray(up_world, dtype=float)

    # 1. Forward (z0)
    z0 = target_pos - camera_pos
    z0 = z0 / np.linalg.norm(z0)

    # 2. Right (x0)
    x0 = np.cross(up_world, z0)
    x0 = x0 / np.linalg.norm(x0)

    # 3. Up (y0)
    y0 = np.cross(z0, x0)

    # 4. Apply roll around z0.
    c = np.cos(roll)
    s = np.sin(roll)
    x = c * x0 + s * y0
    y = -s * x0 + c * y0
    z = z0

    # 5. Rotation matrix (world -> camera)
    rotation = np.vstack([x, y, z])  # Rows are axes.

    # 6. Translation.
    t = -rotation @ camera_pos

    # 7. 3x4 extrinsic.
    extrinsic = np.hstack([rotation, t.reshape(3, 1)])
    return extrinsic
