"""Select the behavior policy that collects the datasets."""

from mirror.envs.spec import load_env_spec


def build_behavior_policy(num_envs, config):
    """Build the behavior policy named by the config.

    Args:
        num_envs: Number of vectorized environments.
        config: Configuration dictionary. ``behavior_policy.algorithm`` must
            be ``"script"``, and ``basic.env_spec`` names the environment,
            whose spec provides the scripted policy.

    Returns:
        Vectorized scripted policy for the environment.

    Raises:
        NotImplementedError: If the configured algorithm is unsupported or
            the environment has no scripted policy.
    """
    basic_config = config["basic"]
    policy_config = config["behavior_policy"]
    if policy_config["algorithm"] == "script":
        env_spec = load_env_spec(basic_config["env_spec"])
        if env_spec.make_behavior_policy is None:
            raise NotImplementedError(f"Scripted policy for env {env_spec.name} not implemented")
        return env_spec.make_behavior_policy(num_envs)

    else:
        raise NotImplementedError(f"Algorithm {policy_config['algorithm']} not implemented")
