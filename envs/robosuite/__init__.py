"""The four robosuite tasks of the paper, connected to MIRROR through `EnvSpec`.

The configs name these specs in ``basic.env_spec``, for example
``"envs.robosuite:CUBE_DROP"``. Importing this module does not import the
task classes: each one is imported when its first environment is built, so
the Cube Dropping and Hammer Lifting tasks never load the NVIDIA-licensed
drawer tasks (see THIRD_PARTY_NOTICES.md).
"""

from functools import partial

from envs.robosuite.env_factory import make_env
from envs.robosuite.scripted_policies.cube_drop import CubeDropPolicy
from envs.robosuite.scripted_policies.drawer_close import DrawerClosePolicy
from envs.robosuite.scripted_policies.drawer_open import DrawerOpenPolicy
from envs.robosuite.scripted_policies.hammer_lift import HammerLiftPolicy
from envs.robosuite.visualization import (
    CUBE_DROP_ACTION_LABELS,
    DRAWER_ACTION_LABELS,
    HAMMER_LIFT_ACTION_LABELS,
    visualize_obs,
)
from mirror.envs import EnvSpec

# Ground-truth yaw angle of the task frame, saved in the datasets for analysis.
TASK_YAW_ANGLE_MODE = "task_yaw_angle"

DRAWER_CLOSE = EnvSpec(
    name="robosuite_drawer_close",
    make_env=partial(make_env, "drawer_close"),
    action_labels=DRAWER_ACTION_LABELS,
    visualize_obs=visualize_obs,
    make_behavior_policy=DrawerClosePolicy,
    ground_truth_observation_modes=(TASK_YAW_ANGLE_MODE,),
)

DRAWER_OPEN = EnvSpec(
    name="robosuite_drawer_open",
    make_env=partial(make_env, "drawer_open"),
    action_labels=DRAWER_ACTION_LABELS,
    visualize_obs=visualize_obs,
    make_behavior_policy=DrawerOpenPolicy,
    ground_truth_observation_modes=(TASK_YAW_ANGLE_MODE,),
)

CUBE_DROP = EnvSpec(
    name="robosuite_cube_drop",
    make_env=partial(make_env, "cube_drop"),
    action_labels=CUBE_DROP_ACTION_LABELS,
    visualize_obs=visualize_obs,
    make_behavior_policy=CubeDropPolicy,
    ground_truth_observation_modes=(TASK_YAW_ANGLE_MODE,),
)

HAMMER_LIFT = EnvSpec(
    name="robosuite_hammer_lift",
    make_env=partial(make_env, "hammer_lift"),
    action_labels=HAMMER_LIFT_ACTION_LABELS,
    visualize_obs=visualize_obs,
    make_behavior_policy=HammerLiftPolicy,
    ground_truth_observation_modes=(TASK_YAW_ANGLE_MODE,),
)
