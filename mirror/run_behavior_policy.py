"""Watch the scripted behavior policy that collects the demonstrations.

Example::

    python -m mirror.run_behavior_policy --exp robosuite_drawer_open --seed 1

Shows the agent-view camera in OpenCV windows, so it needs a display. Press
``q`` in a window to quit.
"""

import argparse
import cv2

from mirror.utils.config import load_yaml_config
from mirror.utils.runtime import setup_runtime
from mirror.envs import build_behavior_policy, build_vec_env, load_env_spec


def parse_args() -> argparse.Namespace:
    """Parse command line options for scripted behavior policy evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Watch the scripted behavior policy that collects the demonstrations. "
            "Needs a display; press q in a window to quit."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Experiment/config selection.
    experiment_args = parser.add_argument_group("experiment")
    experiment_args.add_argument(
        "--exp",
        type=str,
        required=True,
        metavar="NAME",
        help="Experiment config name under configs/behavior, without the .yaml suffix.",
    )
    experiment_args.add_argument(
        "--seed",
        type=int,
        required=True,
        metavar="INT",
        help="Random seed.",
    )
    runtime_args = parser.add_argument_group("runtime")
    runtime_args.add_argument(
        "--num_envs",
        type=int,
        default=1,
        metavar="INT",
        help="Number of parallel environments to render during evaluation.",
    )

    return parser.parse_args()


def show_skipped_frames(infos, vis_obs_func, num_envs):
    """Show the frames that frame skipping hides from the policy.

    Args:
        infos: Step infos of the vectorized environment; each has a
            ``skipped_obs`` list.
        vis_obs_func: Function that turns raw observations into images.
        num_envs: Number of parallel environments.

    Returns:
        ``True`` if ``q`` was pressed, ``False`` otherwise.
    """
    for env_idx, info in enumerate(infos):
        for skipped_obs_raw in info["skipped_obs"]:
            image_obs = vis_obs_func(skipped_obs_raw)
            for k, v in image_obs.items():
                window_name = k if num_envs == 1 else f"env_{env_idx}/{k}"
                cv2.imshow(window_name, cv2.cvtColor(v, cv2.COLOR_RGB2BGR))

                key = cv2.waitKey(1)
                if key == ord('q'):  # Exit on Q.
                    return True
    return False


def main():
    """Roll out the behavior policy until ``q`` is pressed."""
    args = parse_args()

    # Load YAML config.
    config = load_yaml_config(f"configs/behavior/{args.exp}.yaml")

    # Set seed and device.
    seed, _ = setup_runtime(config, args.seed)

    # Unpack config sections.
    basic_config = config["basic"]
    env_config = config["env"]
    # Add the camera image used to display the skipped frame-skip observations.
    if "agentview_image" not in env_config["observation_modes"]:
        env_config["observation_modes"].append("agentview_image")

    num_envs = args.num_envs
    render = True
    env_config["terminate_when_success"] = True

    policy = build_behavior_policy(
        num_envs=num_envs,
        config=config,
    )

    env_spec = load_env_spec(basic_config["env_spec"])
    eval_env = build_vec_env(
        env_spec,
        num_envs=num_envs,
        env_kwargs=env_config,
        seed=seed,
        render=render
    )

    # Policy evaluation loop.
    vis_obs_func = env_spec.visualize_obs
    obs = eval_env.reset()
    while True:
        action = policy.get_action(obs)
        assert action.shape[1] == eval_env.action_space.shape[0], \
            f"Action shape mismatch: {action.shape} vs {eval_env.action_space.shape}"

        obs_next, _, _, infos = eval_env.step(action)
        if show_skipped_frames(infos, vis_obs_func, num_envs):
            break

        key = cv2.waitKey(1)
        if key == ord('q'):  # Exit on Q.
            break
        obs = obs_next

    cv2.destroyAllWindows()
    eval_env.close()


if __name__ == '__main__':
    main()
