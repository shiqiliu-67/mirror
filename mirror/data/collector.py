"""Collect rollouts of a vectorized environment into HDF5 datasets."""

import os
from datetime import datetime
from typing import Any, Dict, List

import h5py
import numpy as np
import torch
from tqdm.auto import tqdm

from mirror.utils.tensor import to_numpy, to_tensor


class DataCollector:
    """Collect environment trajectories and persist them with statistics."""

    def __init__(
        self,
        exp_name: str,
        observation_modes: List[str],
        env: Any,
        device: torch.device,
        seed,
    ):
        """Initialize the data collector.

        Args:
            exp_name: Experiment name used to build the output dataset path.
            observation_modes: Observation keys to record from environment
                observations.
            env: Vectorized environment instance.
            device: Torch device used for tensors and modules.
            seed: Random seed.
        """
        # Experiment configuration.
        self.exp_name = exp_name
        self.env = env
        self.observation_modes = observation_modes
        self.num_envs = env.num_envs
        self.device = device
        self.timestamp = self.set_timestamp()
        self.seed = seed

    def set_timestamp(self) -> str:
        """Generate and store a timestamp string for filenames.

        Returns:
            Timestamp formatted as ``YYYY-MM-DD_HH-MM-SS``.
        """
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.timestamp = ts
        return ts

    @staticmethod
    def update_stats(stats, key: str, data: np.ndarray):
        """Update streaming min, max, mean, and variance statistics.

        Args:
            stats: Running statistics dictionary keyed by dataset name.
            key: Dataset key to update.
            data: Batch of data with batch/environment dimensions first.

        Returns:
            Updated statistics dictionary.

        Raises:
            ValueError: If ``data`` has an unsupported feature rank.
        """
        # Feature dimensionality (exclude batch/env dim at axis 0)
        data_dim = data.ndim - 1

        if data_dim == 0:                  # (N,)
            num_channels = 1
            axis = None
            batch_count = data.size
        elif data_dim == 1:                # (N, C)
            num_channels = data.shape[1]
            axis = (0,)
            batch_count = data.shape[0]
        elif data_dim == 2:                # (N, H, W) -> scalar stats.
            num_channels = 1
            axis = (0, 1, 2)
            batch_count = data.size
        elif data_dim == 3:                # (N, C, H, W) -> per-channel.
            num_channels = data.shape[1]
            axis = (0, 2, 3)
            batch_count = data.size // data.shape[1]
        else:
            raise ValueError(f"Unsupported data shape: {data.shape}")

        if key not in stats:
            stats[key] = {
                "min":  np.full(num_channels,  np.inf,  dtype=np.float64),
                "max":  np.full(num_channels, -np.inf,  dtype=np.float64),
                "mean": np.zeros(num_channels,          dtype=np.float64),
                "M2":   np.zeros(num_channels,          dtype=np.float64),
                "count": 0,
            }

        s = stats[key]
        total_count = s["count"] + batch_count

        # Compute batch stats in float64 to reduce roundoff.
        x = np.asarray(data, dtype=np.float64)  # copy=False if already float64
        batch_min  = np.min(x,  axis=axis)
        batch_max  = np.max(x,  axis=axis)
        batch_mean = np.mean(x, axis=axis)
        batch_var  = np.var(x,  axis=axis, ddof=0)

        delta = batch_mean - s["mean"]

        # Chan's parallel-variance combination.
        s["M2"]   += batch_var * batch_count
        s["M2"]   += (delta**2) * (s["count"] * batch_count / total_count)
        s["mean"] += delta * (batch_count / total_count)
        s["min"]   = np.minimum(s["min"], batch_min)
        s["max"]   = np.maximum(s["max"], batch_max)
        s["count"] = total_count

        return stats

    @torch.no_grad()
    def collect(self, num_steps: int, policy, prefix: str = "train") -> str:
        """Collect rollouts, write them to HDF5, and save stream statistics.

        Args:
            num_steps: Number of vectorized environment steps to collect.
            policy: Policy object with a ``get_action`` method.
            prefix: Output file prefix, such as ``train`` or ``eval``.

        Returns:
            Path to the written HDF5 file.
        """
        # Prepare output file.
        root = f"data/datasets/{self.exp_name}"
        os.makedirs(root, exist_ok=True)

        if self.seed is not None:
            os.makedirs(os.path.join(root, f"seed_{self.seed}"), exist_ok=True)
            file_path = os.path.join(root, f"seed_{self.seed}/{prefix}.hdf5")
        else:
            os.makedirs(os.path.join(root, f"{self.timestamp}"), exist_ok=True)
            file_path = os.path.join(root, f"{self.timestamp}/{prefix}.hdf5")

        datasets: Dict[str, h5py.Dataset] = {}
        stats: Dict[str, Dict[str, np.ndarray]] = {}
        idx = 0

        with h5py.File(
            file_path,
            "w",
        ) as f, tqdm(total=num_steps, smoothing=0.0, desc="Collecting") as pbar:
            # Create data group.
            data_grp = f.create_group("data")

            obs = self.env.reset()
            action = None
            done = None
            while idx < num_steps:

                # 1. Sample trajectory.
                action = policy.get_action(obs)
                action = to_numpy(action)
                action = np.clip(
                    action,
                    self.env.action_space.low,
                    self.env.action_space.high,
                )

                obs_next, r, done, infos = self.env.step(action)

                # Force to terminate for the last episode.
                if idx == (num_steps - 1):
                    done = np.ones_like(done)

                # Get rewards values.
                reward_values = np.array([x["reward_values"] for x in infos])

                # 2. Convert to NumPy.
                batch_data: Dict[str, np.ndarray] = {
                    "action": to_numpy(action),
                    "reward": to_numpy(r),
                    "done": to_numpy(done),
                    "reward_values": to_numpy(reward_values),
                }
                for k, v in obs.items():
                    if k in self.observation_modes:
                        batch_data[f"obs_raw@{k}"] = to_numpy(v)


                # 3. Create HDF5 datasets on first batch.
                if idx == 0:
                    for k, v in batch_data.items():
                        feature_dims = v.shape[1:]
                        chunks = (1, self.num_envs, *feature_dims)
                        datasets[k] = data_grp.create_dataset(
                            name=k,
                            shape=(num_steps, self.num_envs, *feature_dims),
                            dtype=v.dtype,
                            chunks=chunks,
                            compression="lzf" if v.ndim > 2 else None,
                            shuffle=True if v.ndim > 2 else False,
                        )

                # 4. Write data and update stats.
                for k, v in batch_data.items():
                    datasets[k][idx] = v
                    if k not in ("done", ):
                        stats = self.update_stats(stats, k, v)
                batch_data.clear()
                if idx % 2048 == 0:
                    f.flush()

                obs = obs_next
                idx += 1
                pbar.update(1)

            # 5. Finalize statistics.
            stats_grp = f.create_group("stats")
            stats_results = self.calculate_stats(stats)
            for key, vals in stats_results.items():
                for stat_name, stat_val in vals.items():
                    stats_grp.create_dataset(f"{key}@{stat_name}", data=stat_val)
                    print(f"{key} {stat_name}: {stat_val}")

        print(f"Data collection finished. Saved to {file_path}")
        return file_path

    def process(self, in_path: str, chunk_size: int = 1024) -> None:
        """Build valid one-step transition indices inside an HDF5 dataset.

        Args:
            in_path: Path to the HDF5 file to update in place.
            chunk_size: Maximum chunk size for processed datasets.

        Raises:
            ValueError: If raw datasets have incompatible leading dimensions.
        """
        with h5py.File(in_path, "r+") as f:

            # Get the dataset of the raw data.
            ds_data = f["data"]
            first_ds = next(iter(ds_data.values()))
            if len(first_ds.shape) < 2:
                raise ValueError("Datasets must have at least (num_steps, num_envs, …) dimensions.")
            num_steps, num_envs = first_ds.shape[:2]

            # assert same size for all items
            for name, ds in ds_data.items():
                if ds.shape[:2] != (num_steps, num_envs):
                    raise ValueError(f"Dataset '{name}' has mismatching leading dims {ds.shape[:2]} != {(num_steps, num_envs)}")

            # Preload the done, action, reward data.
            done_all = ds_data["done"][:]
            action_all = ds_data["action"][:]
            reward_all = ds_data["reward"][:]
            reward_values_all = ds_data["reward_values"][:]

            # Build indices vectorized.
            starts = np.arange(num_steps, dtype=int)
            envs = np.arange(num_envs, dtype=int)
            S, E = np.meshgrid(starts, envs, indexing="ij")
            curr_indices = np.column_stack((S.ravel(), E.ravel()))
            next_indices = curr_indices.copy()
            next_indices[:, 0] += 1

            # Valid time bounds.
            valid = next_indices[:, 0] < num_steps
            curr_indices = curr_indices[valid]
            next_indices = next_indices[valid]

            # Filter any done in (start .. end) inclusive, remove terminal rewards and other episode data.
            for i in range(0, 2):
                done_mask = done_all[curr_indices[:, 0] + i, curr_indices[:, 1]]
                keep = ~done_mask
                curr_indices = curr_indices[keep]
                next_indices = next_indices[keep]

            # Get action and reward for the segments.
            actions = action_all[curr_indices[:, 0], curr_indices[:, 1]]
            rewards = reward_all[curr_indices[:, 0], curr_indices[:, 1]]
            reward_values = reward_values_all[curr_indices[:, 0], curr_indices[:, 1]]

            # Get processed data.
            processed_data: Dict[str, np.ndarray] = {
                "action": actions,
                "reward": rewards,
                "reward_values": reward_values,
                "curr_index": curr_indices,
                "next_index": next_indices,
            }

            # Create dataset and save data.
            if "processed" in f:
                del f["processed"]
            grp_processed = f.create_group("processed")

            # Save data to hdf5.
            ds_size = actions.shape[0]
            chunk_size = min(chunk_size, ds_size)
            print(f"Processed {ds_size} transitions.")

            print("Saving processed data to HDF5...")
            for k, v in processed_data.items():
                ds = grp_processed.create_dataset(
                    name=k,
                    shape=(ds_size, *v.shape[1:]),
                    dtype=v.dtype,
                    chunks=(chunk_size, *v.shape[1:]),
                )
                ds[:] = v

            print("Processed data saved.")



    @staticmethod
    def calculate_stats(
        stats: Dict[str, Dict[str, np.ndarray]]
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Finalize streaming statistics.

        Args:
            stats: Running statistics dictionary produced by
                :meth:`update_stats`.

        Returns:
            Mapping from dataset key to ``max``, ``min``, ``mean``, and
            ``std`` arrays.
        """
        result: Dict[str, Dict[str, np.ndarray]] = {}
        for key, s in stats.items():
            result[key] = {
                "max": s["max"],
                "min": s["min"],
                "mean": s["mean"],
                "std": np.sqrt(s["M2"] / s["count"]),
            }
        return result

    @torch.inference_mode()
    def add_features(
        self,
        file_path: str,
        autoencoder: torch.nn.Module,
        key_x: List[str],
        key_feature: str,
        name_dict: Dict[str, str],
        batch_size: int = 128,
    ) -> None:
        """Encode observations with an autoencoder and append features.

        Args:
            file_path: HDF5 file to update in place.
            autoencoder: Model exposing an ``encode`` method.
            key_x: Raw HDF5 data keys used as encoder inputs.
            key_feature: Destination feature dataset key.
            name_dict: Mapping from HDF5 keys to model input names.
            batch_size: Encoding batch size.
        """
        assert isinstance(key_x, List)

        model = autoencoder.to(self.device).eval()
        stats: Dict[str, Dict[str, np.ndarray]] = {}

        with h5py.File(file_path, "a") as f:
            # Remove existing feature dataset.
            ds_data = f["data"]
            if key_feature in ds_data:
                del ds_data[key_feature]

            # Determine number of samples and warm-up inputs.
            ds0 = ds_data[key_x[0]]
            num_samples = ds0.shape[0]
            # Explicitly build input dict for encoding.
            warm_np = {}
            for key, name in name_dict.items():
                data = ds_data[key][: min(batch_size, num_samples)]
                warm_np[name] = data

            # Warm-up encode to get feature shape.
            warm_t = to_tensor(warm_np, device=self.device)
            warm_feature, _ = model.encode(warm_t)
            feature_shape = tuple(warm_feature.shape[1:])
            feature_dtype = warm_feature.cpu().numpy().dtype

            # Create dataset for new features.
            ds_feature = ds_data.create_dataset(
                key_feature,
                shape=(num_samples, *feature_shape),
                dtype=feature_dtype,
                chunks=(min(1024, num_samples), *feature_shape),
            )

            # Batch encoding loop.
            with tqdm(total=num_samples, desc=f"Encoding {key_feature}", smoothing=0.0) as pbar:
                for start in range(0, num_samples, batch_size):
                    end = min(start + batch_size, num_samples)

                    # Prepare batch inputs explicitly.
                    x_np: Dict[str, np.ndarray] = {}
                    for key, name in name_dict.items():
                        data_slice = ds_data[key][start:end]
                        x_np[name] = data_slice

                    x_t = to_tensor(x_np, device=self.device)
                    features, _ = model.encode(x_t)
                    data = features.cpu().numpy()
                    ds_feature[start:end] = data
                    stats = self.update_stats(stats, key_feature, data)
                    pbar.update(end - start)

            # Finalize and write stats.
            stats_grp = f.require_group("stats")
            stats_results = self.calculate_stats(stats)
            for key, vals in stats_results.items():
                for stat_name, stat_val in vals.items():
                    ds_name = f"{key}@{stat_name}"
                    if ds_name in stats_grp:
                        del stats_grp[ds_name]
                    stats_grp.create_dataset(ds_name, data=stat_val)
                    print(f"{key} {stat_name}: {stat_val}")
