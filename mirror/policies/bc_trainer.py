"""Behavior cloning: the policy wrapper and the trainer with evaluation and videos."""

import os
from datetime import datetime

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
import wandb
from tqdm import tqdm

from mirror.utils.runtime import get_wandb_mode
from mirror.utils.tensor import to_numpy, to_tensor


class BCPolicy(nn.Module):
    """Thin BC policy wrapper around a network that returns action mean and log std."""

    def __init__(
        self,
        network,
        device="cpu",
        min_log_std=-5.0,
        max_log_std=2.0,
    ):
        """Initialize the policy.

        Args:
            network: Module that maps a feature dictionary to an action mean
                and a log standard deviation.
            device: Torch device used for tensors and modules.
            min_log_std: Lower clamp for the log standard deviation.
            max_log_std: Upper clamp for the log standard deviation.
        """
        super().__init__()
        self.device = torch.device(device)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)

        self.network = network.to(self.device)
        self.to(self.device)

    def _mu_logstd(self, x_dict):
        """Return the action mean and the clamped log standard deviation."""
        mu, log_std = self.network(x_dict)
        # Keep the network's scale output in the range expected by downstream callers.
        log_std = torch.clamp(log_std, self.min_log_std, self.max_log_std)
        return mu, log_std

    def forward(self, x_dict):
        """Return the action mean for a batch of feature dictionaries."""
        mu, _ = self._mu_logstd(x_dict)
        return mu

    def _sample_action(self, x_dict, deterministic: bool = True):
        """Return the action mean; only deterministic selection is implemented."""
        if not deterministic:
            raise NotImplementedError("Only deterministic action selection is implemented.")

        # The policy network already returns the final bounded action mean.
        mu_action, _ = self._mu_logstd(x_dict)
        return mu_action

    @torch.inference_mode()
    def predict(self, obs, deterministic=True):
        """Predict actions for a batch of observation features.

        Args:
            obs: Observation feature dictionary (arrays or tensors).
            deterministic: Must be ``True``; stochastic actions are not
                implemented.

        Returns:
            Tuple of the actions as a NumPy array and ``None``.
        """
        x = to_tensor(obs, device=self.device, dtype=torch.float32)
        actions = self._sample_action(x, deterministic=deterministic)
        return to_numpy(actions), None

    def get_loss(
        self,
        obs,
        actions,
        loss_type: str = "nll",
        reduction: str = "mean",
    ):
        """Return the behavior-cloning loss.

        Args:
            obs: Observation feature dictionary.
            actions: Target actions.
            loss_type: ``"mse"``; ``"nll"`` is not implemented.
            reduction: ``"mean"``, ``"sum"``, or anything else for a
                per-sample mean.

        Returns:
            Tuple of the loss tensor and a dictionary with the mean squared
            error.

        Raises:
            NotImplementedError: If ``loss_type`` is ``"nll"``.
            ValueError: If ``loss_type`` is unknown.
        """
        x = to_tensor(obs, device=self.device, dtype=torch.float32)
        a = torch.as_tensor(actions, device=self.device, dtype=torch.float32)

        if loss_type.lower() == "mse":
            pred = self.forward(x)
            mse = (pred - a).pow(2)
            if reduction == "mean":
                loss = mse.mean()
            elif reduction == "sum":
                loss = mse.sum()
            else:
                loss = mse.mean(dim=-1)
            return loss, {"mse": mse.mean().item()}

        if loss_type.lower() == "nll":
            raise NotImplementedError("NLL loss is not implemented for tanh-squashed actions.")

        raise ValueError(f"Unknown loss_type: {loss_type}. Use 'nll' or 'mse'.")


class BCTrainer:
    """Behavior cloning trainer plus evaluation, visualization, and logging helpers."""

    def __init__(
        self,
        exp_name,
        exp_model,
        eval_env,
        vis_env,
        dataset,
        obs_group_feature_extractor,
        policy,
        loss_type,
        batch_size,
        num_steps,
        save_gap,
        num_eval,
        num_final_eval,
        num_vis,
        device,
        seed,
        debug,
        obs_visualizer=None,
    ):
        """Initialize the trainer.

        Args:
            exp_name: Experiment name. Names the checkpoint, video and result
                folders and the W&B project.
            exp_model: Policy type (``bc``, ``discovered`` or ``exsym``).
                Stored but not used.
            eval_env: Vectorized environment for evaluation episodes.
            vis_env: Single rendering environment for videos.
            dataset: Training dataset of observation features and actions
                (``None`` when only evaluating).
            obs_group_feature_extractor: Module that maps raw observations
                to the policy's observation features.
            policy: :class:`BCPolicy` to train.
            loss_type: Loss passed to :meth:`BCPolicy.get_loss`.
            batch_size: Training batch size.
            num_steps: Number of optimizer steps.
            save_gap: Save a checkpoint every this many steps.
            num_eval: Stored but not used.
            num_final_eval: Number of episodes per task in
                :meth:`evaluate_checkpoint`.
            num_vis: Number of video episodes per task in
                :meth:`evaluate_checkpoint`.
            device: Torch device used for tensors and modules.
            seed: Random seed. Names the run and the result folders.
            debug: Whether this is a smoke-test run. Stored but not used.
            obs_visualizer: Function that turns raw observations into images
                for the videos.
        """
        self.exp_name = exp_name
        self.exp_model = exp_model
        self.eval_env = eval_env
        self.vis_env = vis_env
        self.dataset = dataset
        self.seed = seed
        self.debug = debug
        self.device = torch.device(device)

        self.loss_type = loss_type
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.save_gap = save_gap
        self.num_eval = num_eval
        self.num_final_eval = num_final_eval
        self.num_vis = num_vis

        self.policy = policy.to(self.device)
        self.obs_group_feature_extractor = obs_group_feature_extractor.to(self.device)
        self.obs_visualizer = obs_visualizer

        self.optim = torch.optim.Adam(
            self.policy.parameters(),
            lr=3e-4,
        )

        self._wandb_active = False

        # Reset once at startup so vector env state is initialized before eval.
        self.eval_env.reset()

    @staticmethod
    def _result_model_name(run_name):
        """Return the result folder name: ``run_name`` without its ``bc_`` prefix."""
        return run_name[len("bc_"):] if run_name.startswith("bc_") else run_name

    def save_success_rates(self, success_rates, step):
        """Write the success rates of a checkpoint to ``success_rate.npz``.

        The file is ``evaluation_results/policy_models/<exp>/<model>/seed_<seed>/<step>/success_rate.npz``.

        Args:
            success_rates: Mapping from task name to success rate.
            step: Training step of the evaluated checkpoint.
        """
        config_name = self.exp_name
        model_name = self._result_model_name(self.run_base_name)
        save_dir = os.path.join(
            "evaluation_results",
            "policy_models",
            config_name,
            model_name,
            f"seed_{self.seed}",
            str(step),
        )
        os.makedirs(save_dir, exist_ok=True)

        task_names = list(success_rates.keys())
        payload = {
            "task_names": np.array(task_names, dtype=str),
            "success_rates": np.array(
                [success_rates[task_name] for task_name in task_names],
                dtype=np.float64,
            ),
            "num_eval": np.array([self.num_final_eval], dtype=np.int64),
            "checkpoint_step": np.array([step], dtype=np.int64),
            "seed": np.array([self.seed], dtype=np.int64),
            "exp_name": np.array([self.exp_name], dtype=str),
            "config_name": np.array([config_name], dtype=str),
            "model_name": np.array([model_name], dtype=str),
        }

        save_path = os.path.join(save_dir, "success_rate.npz")
        np.savez_compressed(save_path, **payload)
        print(f"Saved final task success rates to {save_path}")


    # Training.


    def fit(self, run_name, eval_tasks=None):
        """Train the policy and save checkpoints every ``save_gap`` steps.

        Training starts with a one-episode evaluation per task as a sanity
        check. The full evaluation is run separately with
        :meth:`evaluate_checkpoint`.

        Args:
            run_name: Run name prefix such as ``bc`` or ``bc_discovered_c16``.
                Checkpoints go to
                ``data/policy_models/<exp>/seed_<seed>_<run_name>_<timestamp>/<step>/``.
            eval_tasks: Tasks for the sanity-check evaluation, or ``None``
                for the default task.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_base_name = run_name
        self.run_name = f"seed_{self.seed}_{run_name}_{timestamp}"
        eval_tasks = [None] if eval_tasks is None else eval_tasks

        # Quick sanity-check eval before any optimizer updates.
        initial_log = self._evaluate_tasks(eval_tasks, num_eval=1)
        if initial_log:
            self._log_to_wandb(0, initial_log)

        dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
        )
        data_iter = iter(dataloader)

        self.policy.train()
        for step_idx in tqdm(range(1, self.num_steps + 1), desc=f"Training {self.run_name}"):
            # Recreate the iterator at epoch boundaries so num_steps controls updates.
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            batch = to_tensor(batch, device=self.device, dtype=torch.float32)

            loss, _ = self.policy.get_loss(
                batch,
                batch["action"],
                loss_type=self.loss_type,
                reduction="mean",
            )

            self.optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optim.step()

            log = {}
            if step_idx % 100 == 0:
                log["train/loss"] = loss.item()

            if step_idx % self.save_gap == 0 and step_idx > 0:
                self.save_checkpoint(step=step_idx)

            if log:
                self._log_to_wandb(step_idx, log)

    def _evaluate_tasks(self, eval_tasks, num_eval, return_success_rates=False):
        """Evaluate the policy on each task.

        Args:
            eval_tasks: Task names (``None`` for the default task).
            num_eval: Number of evaluation episodes per task.
            return_success_rates: Whether to also return the success rates.

        Returns:
            Dictionary of metrics for logging, and, if
            ``return_success_rates`` is set, a mapping from task name to
            success rate.
        """
        if num_eval <= 0:
            if return_success_rates:
                return {}, {}
            return {}

        log = {}
        success_rates = {}
        for task in eval_tasks:
            eval_results = self.eval_policy(num_eval=num_eval, task=task)
            task_name = "default" if task is None else task
            for key, value in eval_results.items():
                log[f"eval {task_name}/{key}"] = value
                print(f"    eval {task_name}/{key}: {value}")
            success_rates[task_name] = eval_results["success_rate"]
        if return_success_rates:
            return log, success_rates
        return log


    # Checkpointing.


    def save_checkpoint(self, step: int):
        """Save the policy network weights for one training step.

        Args:
            step: Current training step.
        """
        checkpoint_dir = f"data/policy_models/{self.exp_name}/{self.run_name}/{step}"
        os.makedirs(checkpoint_dir, exist_ok=True)
        torch.save(
            self.policy.network.state_dict(),
            os.path.join(checkpoint_dir, "policy.pt"),
        )
        print(f"Saved BC policy checkpoint at step {step} to {checkpoint_dir}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load policy network weights from a ``policy.pt`` file.

        Args:
            checkpoint_path: Path to the checkpoint.
        """
        self.policy.network.load_state_dict(
            torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        )

    def evaluate_checkpoint(
        self,
        run_base_name: str,
        run_name: str,
        checkpoint_path: str,
        checkpoint_step: int,
        eval_tasks=None,
    ):
        """Load a saved policy checkpoint and run final evaluation without training.

        Args:
            run_base_name: Stable model name such as ``bc`` or ``bc_exsym_c16``.
            run_name: Full saved run directory name.
            checkpoint_path: Path to the saved ``policy.pt`` file.
            checkpoint_step: Training step associated with the checkpoint.
            eval_tasks: Optional list of tasks to evaluate.
        """
        self.run_base_name = run_base_name
        self.run_name = run_name
        eval_tasks = [None] if eval_tasks is None else eval_tasks

        self.load_checkpoint(checkpoint_path)
        final_eval_log, final_success_rates = self._evaluate_tasks(
            eval_tasks,
            num_eval=self.num_final_eval,
            return_success_rates=True,
        )
        self.save_success_rates(final_success_rates, step=checkpoint_step)
        if self.num_vis > 0:
            for task in eval_tasks:
                self.vis_policy(step=checkpoint_step, num_vis=self.num_vis, task=task)
        return final_eval_log


    # Policy rollout, evaluation, and visualization.


    @torch.inference_mode()
    def get_action(self, obs, deterministic=True):
        """Return actions for a batch of raw observations.

        Args:
            obs: Raw observation dictionary from the environment.
            deterministic: Must be ``True``.

        Returns:
            Actions as a NumPy array.
        """
        self.policy.eval()
        self.obs_group_feature_extractor.eval()

        obs = to_tensor(obs, dtype=torch.float32, device=self.device)
        obs_group_feature = self.obs_group_feature_extractor(obs)
        actions, _ = self.policy.predict(obs_group_feature, deterministic=deterministic)
        return actions

    @torch.inference_mode()
    def eval_policy(self, num_eval=20, task=None):
        """Run evaluation episodes in parallel environments.

        Args:
            num_eval: Number of evaluation episodes.
            task: Optional task override.

        Returns:
            Dictionary with ``mean_reward``, ``std_reward`` and
            ``success_rate``.
        """
        self.policy.eval()
        self.obs_group_feature_extractor.eval()

        num_envs = self.eval_env.num_envs
        episode_rewards = np.zeros(num_envs, dtype=np.float32)
        # worker_indices maps requested episode id to vector-env slot id.
        # A value of -1 means the episode has not been assigned to a slot yet.
        worker_indices = -1 * np.ones(num_eval, dtype=np.int32)
        worker_dones = np.zeros(num_eval, dtype=bool)
        eval_rewards = np.zeros(num_eval, dtype=np.float32)
        eval_success = np.zeros(num_eval, dtype=np.int32)

        if task is not None:
            self.eval_env.env_method("set_task_names", [task])

        obs = self.eval_env.reset()
        worker_indices[: min(num_envs, num_eval)] = np.arange(min(num_envs, num_eval))

        while not np.all(worker_dones):
            actions = self.get_action(obs, deterministic=True)
            next_obs, rewards, dones, infos = self.eval_env.step(actions)

            # Map each live environment slot to the episode id currently assigned to it.
            active_ep_for_env = np.full(num_envs, -1, dtype=np.int32)
            for ep_id in range(num_eval):
                env_id = worker_indices[ep_id]
                if env_id >= 0 and not worker_dones[ep_id]:
                    active_ep_for_env[env_id] = ep_id

            for env_id in range(num_envs):
                ep_id = active_ep_for_env[env_id]
                if ep_id == -1:
                    continue

                episode_rewards[env_id] += float(rewards[env_id])
                if not dones[env_id]:
                    continue

                eval_rewards[ep_id] = episode_rewards[env_id]

                info = infos[env_id] if infos is not None else {}
                if "success" not in info:
                    raise KeyError("No success key found in info dict during BC eval.")
                eval_success[ep_id] = int(info["success"])

                worker_dones[ep_id] = True
                episode_rewards[env_id] = 0.0

                # Reuse freed env slots until we reach the requested episode count.
                remaining = np.where(worker_indices == -1)[0]
                if len(remaining) > 0:
                    worker_indices[remaining[0]] = env_id

                success_rate = np.sum(eval_success) / np.sum(worker_dones)

                print(
                    f"Eval Progress: {np.sum(eval_success)}/{np.sum(worker_dones)}, success rate {100 * success_rate:.2f}%"
                )

            obs = next_obs

        return {
            "mean_reward": float(eval_rewards.mean()),
            "std_reward": float(eval_rewards.std()),
            "success_rate": float(eval_success.mean()),
        }

    @torch.inference_mode()
    def vis_policy(self, step, num_vis, task=None):
        """Record videos of policy episodes.

        Videos are written to
        ``data/videos/<exp>/<run>/<step>/<task>/<stream>/ep_<n>.mp4``.

        Args:
            step: Training step of the checkpoint, used in the folder name.
            num_vis: Number of episodes to record.
            task: Optional task override.
        """
        self.policy.eval()
        self.obs_group_feature_extractor.eval()
        assert self.vis_env.num_envs == 1, (
            f"Visualization env must have num_envs=1, got {self.vis_env.num_envs}"
        )

        if task is not None:
            self.vis_env.env_method("set_task_names", [task])

        episode_count = 0
        obs_raw = self.vis_env.reset()
        # Each key tracks one video stream for the current episode.
        frame_buffer = {}

        while episode_count < num_vis:
            actions = self.get_action(obs_raw, deterministic=True)
            next_obs_raw, rewards, dones, infos = self.vis_env.step(actions)
            del rewards

            for skipped_obs_raw in infos[0]["skipped_obs"]:
                # Save visualization frames for every skipped simulator step, not just the final one.
                image_obs = self.obs_visualizer(skipped_obs_raw)
                for key, value in image_obs.items():
                    if key not in frame_buffer:
                        frame_buffer[key] = []
                    frame_buffer[key].append(np.flipud(value))

            for skipped_image in infos[0]["rendered_images"]:
                if "env_render" not in frame_buffer:
                    frame_buffer["env_render"] = []
                frame_buffer["env_render"].append(skipped_image)

            if dones[0]:
                episode_count += 1
                print(f"Visualization: completed {episode_count}/{num_vis} episodes.")

                task_name = task if task is not None else "default"
                for key, frames in frame_buffer.items():
                    video_dir = f"data/videos/{self.exp_name}/{self.run_name}/{step}/{task_name}/{key}"
                    video_path = os.path.join(video_dir, f"ep_{episode_count}.mp4")
                    os.makedirs(video_dir, exist_ok=True)

                    with imageio.get_writer(
                        video_path,
                        fps=20,
                        codec="libx264",
                        pixelformat="yuv420p",
                    ) as writer:
                        for frame in frames:
                            writer.append_data(frame)

                    print(f"Saved video: {video_path}")

                frame_buffer = {}

            obs_raw = next_obs_raw


    # Logging.


    def _ensure_wandb(self):
        """Start a Weights & Biases run if logging is not active.

        The run is offline unless ``WANDB_MODE`` says otherwise; see
        :func:`mirror.utils.runtime.get_wandb_mode`.
        """
        if self._wandb_active:
            return

        wandb.init(
            project=f"policy_{self.exp_name}",
            name=self.run_name,
            mode=get_wandb_mode(),
        )
        self._wandb_active = True

    def _log_to_wandb(self, step_idx: int, log):
        """Log metrics to Weights & Biases.

        Args:
            step_idx: Current training step.
            log: Metrics to log.
        """
        self._ensure_wandb()
        wandb.log(log, step=step_idx, commit=True)
