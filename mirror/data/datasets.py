"""PyTorch datasets over the HDF5 files written by the data collector."""

from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from mirror.utils.tensor import to_numpy


class BaseDataset(Dataset):
    """HDF5-backed dataset with optional in-memory cache for faster reads."""

    def __init__(self, hdf5_path: str, vector_cache_size: int = -1, image_cache_size: int = -1, portion: float = 1.0):
        """Initialize the base HDF5 dataset.

        Args:
            hdf5_path: Path to a processed HDF5 dataset.
            vector_cache_size: Maximum number of vector entries to cache, ``-1``
                for all, or ``0`` for none.
            image_cache_size: Maximum number of image entries to cache, ``-1``
                for all, or ``0`` for none.
            portion: Fraction of the time dimension to expose.
        """
        self.hdf5_path = hdf5_path
        self.file = h5py.File(self.hdf5_path, 'r')
        # Preload processed data based on the requested portion.
        self.length = None
        self.valid_curr_indices = None
        self.valid_next_indices = None
        self.valid_actions = None
        self.valid_rewards = None
        self.valid_reward_values = None
        self.num_used_steps = None
        self.num_envs = None
        self._initialize_valid_data(portion)
        # Cache metadata.
        self._cache: Dict[str, np.ndarray] = {}
        self._cache_size: Dict[str, int] = {}
        self._vector_cache_size = vector_cache_size
        self._image_cache_size = image_cache_size
        self._disk_read_warned = set()
        self.close()

    def _initialize_valid_data(self, portion: float) -> None:
        """Load valid transition indices and processed arrays.

        Args:
            portion: Fraction of the recorded time steps to keep.
        """
        self._ensure_open()
        assert portion > 0.0 and portion <= 1.0, f"Portion must be in (0, 1], not {portion}."
        # Use only a portion of the data for learning.
        num_steps, num_envs = self.file['data']['action'].shape[0:2]
        num_used_steps = int(num_steps * portion)
        curr_indices = self.file["processed"]["curr_index"][:]
        next_indices = self.file["processed"]["next_index"][:]
        # Get the valid masks based on the used steps.
        valid = (curr_indices[:, 0] < num_used_steps) & (next_indices[:, 0] < num_used_steps)
        # Update the valid data.
        self.valid_curr_indices = curr_indices[valid].copy()
        self.valid_next_indices = next_indices[valid].copy()
        self.valid_actions = self.file["processed"]["action"][valid].copy()
        self.valid_rewards = self.file["processed"]["reward"][valid].copy()
        self.valid_reward_values = self.file["processed"]["reward_values"][valid].copy()
        self.length = self.valid_curr_indices.shape[0]
        self.num_used_steps = num_used_steps
        self.num_envs = num_envs
        # Print info.
        print(f"Total data number: {curr_indices.shape[0]}")
        print(f"Used data number: {self.valid_curr_indices.shape[0]}")
        print(f"Percentage of data used for learning: {self.valid_curr_indices.shape[0]/(num_steps * num_envs)*100:.2f}%")

    def __len__(self) -> int:
        """Return the number of available samples.

        Returns:
            Number of items in the dataset or wrapper.
        """
        return self.length

    def close(self) -> None:
        """Close the HDF5 file to allow re-opening per worker."""
        if self.file is not None:
            self.file.close()
            self.file = None

    def _ensure_open(self) -> None:
        """Re-open the HDF5 file if closed."""
        if self.file is None:
            self.file = h5py.File(self.hdf5_path, 'r')

    def _preload_data(self, grp, name: str) -> None:
        """Preload first _cache_size samples of dataset `name` into RAM."""
        self._ensure_open()
        # Check whether the data is image or vector.
        first_ds = self.file[grp][name]

        # Get the shape of num_envs and num_steps.
        num_steps, num_envs = first_ds.shape[:2]

        # Determine cache size based on data type.
        if len(first_ds.shape) > 3:
            cache_size = self._image_cache_size
        else:
            cache_size = self._vector_cache_size

        # Do not cache when cache_size == 0.
        if cache_size == 0:
            print(f"No caching for {grp}/{name}.")
            return

        # Cache all data if cache_size == -1.
        if cache_size == -1:
            cache_step_size = self.num_used_steps
        else:
            cache_step_size = min(cache_size // num_envs, self.num_used_steps)

        # Read data from the file and cache it.
        data = self.file[grp][name][:cache_step_size]
        cache_name = f"{grp}@{name}"
        self._cache[cache_name] = data.copy()
        self._cache_size[cache_name] = cache_step_size
        print(f"\nPre-loaded {cache_step_size} steps of {grp}/{name} into RAM.")
        print(f"    Total data number: {num_steps * num_envs}")
        print(f"    Used data for learning: {self.num_used_steps * num_envs}")
        print(f"    Cached data number: {cache_step_size * num_envs}")
        print(f"    Data shape: {data.shape}")
        print(f"    Percentage of data used: {self.num_used_steps/(num_steps)*100:.2f}%")
        print(f"    Percentage of data cached: {cache_step_size/(num_steps)*100:.2f}%")

    def _preload(self, grp, name: str) -> None:
        """Preload dataset ``grp/name`` into RAM, up to the configured cache size.

        Only the ``data`` group can be preloaded; the ``processed`` arrays are
        always loaded when the dataset is created.
        """
        if grp == "processed":
            raise NotImplementedError("Pre-loading processed data is not required, they should be preloaded automatically.")
        elif grp == "data":
            self._preload_data(grp, name)
        else:
            raise RuntimeError("Invalid group name")

    def _get_data(self, name: str, idx) -> np.ndarray:
        """Read a raw dataset entry from cache or disk.

        Args:
            name: Dataset name under the HDF5 ``data`` group.
            idx: Time/environment index or slice.

        Returns:
            Requested array from the dataset.
        """
        # Get the group name based on the name.
        cache_name =  f"data@{name}"

        # Try to get from cache.
        key = (idx,) if isinstance(idx, int) else tuple(idx)
        if cache_name in self._cache and key[0] < self._cache_size[cache_name]:
            return self._cache[cache_name][key]

        # Get data from the file; warn once per dataset.
        self._ensure_open()
        if name not in self._disk_read_warned:
            self._disk_read_warned.add(name)
            print(f"[Warning] Reading data/{name} from disk. Consider pre-loading it to RAM for faster access.")
        data = self.file["data"][name][key]
        return data

    def get_stats(self, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Retrieve stored statistics for a dataset.

        Args:
            name: Dataset key used when statistics were saved.

        Returns:
            Tuple containing mean, standard deviation, minimum, and maximum.
        """
        self._ensure_open()
        x_mean = self.file[f'stats/{name}@mean'][()]
        x_std = self.file[f'stats/{name}@std'][()]
        x_min = self.file[f'stats/{name}@min'][()]
        x_max = self.file[f'stats/{name}@max'][()]
        self.close()
        return x_mean, x_std, x_min, x_max


class ObsRawDataset(BaseDataset):
    """Dataset for raw observations (optionally preloaded)."""

    def __init__(
        self,
        hdf5_path: str,
        observation_mode: str,
        image_cache_size: int = -1,
        vector_cache_size: int = -1,
        preprocess_data_func=None,
        preprocess_target_func=None,
        portion: float = 1.0
    ):
        """Initialize a raw-observation reconstruction dataset.

        Args:
            hdf5_path: Path to a processed HDF5 dataset.
            observation_mode: Raw observation mode to read.
            image_cache_size: Image cache size passed to :class:`BaseDataset`.
            vector_cache_size: Vector cache size passed to :class:`BaseDataset`.
            preprocess_data_func: Optional transform for the input
                observation.
            preprocess_target_func: Optional transform for the reconstruction
                target.
            portion: Fraction of recorded time steps to expose.
        """
        super().__init__(
            hdf5_path,
            image_cache_size=image_cache_size,
            vector_cache_size=vector_cache_size,
            portion=portion
        )
        self.observation_mode = observation_mode
        self.preprocess_data_func = preprocess_data_func
        self.preprocess_target_func = preprocess_target_func

        print(f"Pre-loading data.")
        self._preload("data", f'obs_raw@{self.observation_mode}')
        print("Pre-loading finished.")
        self.close()

        self.length = self.num_used_steps * self.num_envs

    def __getitem__(self, idx: int) -> np.ndarray:
        """Return a dataset sample.

        Args:
            idx: Sample index.

        Returns:
            Dataset item at the requested index.
        """
        step_idx = idx % self.num_used_steps
        env_idx = idx // self.num_used_steps
        data_index = (step_idx, env_idx)
        outs = {}
        obs = self._get_data(f'obs_raw@{self.observation_mode}', data_index)
        if self.preprocess_data_func is not None:
            outs['obs_data'] = self.preprocess_data_func(obs)
        else:
            outs['obs_data'] = obs
        if self.preprocess_target_func is not None:
            outs['obs_target'] = self.preprocess_target_func(obs)
        else:
            outs['obs_target'] = obs
        return outs


class SymmetryDataset(BaseDataset):
    """Transitions of observation features, actions and reward vectors.

    Each item has ``obs`` and ``obs_next`` (the ``obs_feature@<modes>`` features added
    by ``mirror.add_obs_feature``), ``action`` and ``reward`` (the reward vector),
    plus ``obs_raw`` and ``obs_raw_next`` when ``load_raw_obs`` is set. Used
    to train the symmetry model.
    """

    def __init__(
        self,
        hdf5_path: str,
        observation_modes: List[str],
        preload: bool = True,
        portion: float = 1.0,
        load_raw_obs: bool = True
    ):
        """Initialize a latent-feature transition dataset.

        Args:
            hdf5_path: Path to a processed HDF5 dataset.
            observation_modes: Observation modes used to form the latent key.
            preload: Whether to preload encoded and raw observations.
            portion: Fraction of recorded time steps to expose.
            load_raw_obs: Whether to include raw current and next observations.
        """
        super().__init__(hdf5_path, portion=portion)

        self.load_raw_obs = load_raw_obs
        self.observation_modes = observation_modes
        self.obs_mode_str = "+".join(observation_modes)
        if preload:
            print("Pre-loading dataset.")

            # Load encoded observations.
            try:
                self._preload("data", f"obs_feature@{self.obs_mode_str}")
            except Exception as e:
                print(f"Error occurred while pre-loading dataset: {e}")
                raise RuntimeError("Did you run the add_features function?")

            if load_raw_obs:
                for mode in observation_modes:
                    self._preload("data", f'obs_raw@{mode}')
            print("Pre-loading finished.")

        self.close()

    def __getitem__(self, idx: int):
        """Return a dataset sample.

        Args:
            idx: Sample index.

        Returns:
            Dataset item at the requested index.
        """
        outs = {}
        curr_index = self.valid_curr_indices[idx]
        next_index = self.valid_next_indices[idx]
        outs['obs'] = self._get_data(f'obs_feature@{self.obs_mode_str}', curr_index)
        outs['obs_next'] = self._get_data(f'obs_feature@{self.obs_mode_str}', next_index)
        outs['action'] = self.valid_actions[idx]
        outs['reward'] = self.valid_reward_values[idx]

        if self.load_raw_obs:
            outs['obs_raw'] = {mode: self._get_data(f'obs_raw@{mode}', curr_index) for mode in self.observation_modes}
            outs['obs_raw_next'] = {mode: self._get_data(f'obs_raw@{mode}', next_index) for mode in self.observation_modes}
        return outs


class SymmetryEvalDataset(BaseDataset):
    """Transitions of raw observations, actions and reward vectors.

    Each item has ``obs_raw``, ``obs_raw_next``, ``action`` and ``reward`` (the
    reward vector), plus ``task_yaw_angle`` when the dataset recorded it.
    Used to evaluate symmetries.
    """

    def __init__(
        self,
        hdf5_path: str,
        observation_modes: List[str],
        preload: bool = True,
        portion: float = 1.0,
    ):
        """Initialize a raw-observation transition dataset for symmetry metrics.

        Args:
            hdf5_path: Path to a processed HDF5 dataset.
            observation_modes: Raw observation modes to include.
            preload: Whether to preload raw observations.
            portion: Fraction of recorded time steps to expose.
        """
        super().__init__(hdf5_path, portion=portion)

        self.observation_modes = observation_modes
        if preload:
            print("Pre-loading dataset.")
            # Load raw observations.
            for mode in self.observation_modes:
                self._preload("data", f'obs_raw@{mode}')
            try:
                self._preload("data", f'obs_raw@task_yaw_angle')
                self._is_yaw_angle = True
            except Exception as e:
                self._is_yaw_angle = False
                print(f"Error occurred while pre-loading task_yaw_angle: {e}")
            print("Pre-loading finished.")

        self.close()

    def __getitem__(self, idx: int):
        """Return a dataset sample.

        Args:
            idx: Sample index.

        Returns:
            Dataset item at the requested index.
        """
        outs = {}
        curr_index = self.valid_curr_indices[idx]
        next_index = self.valid_next_indices[idx]
        outs['obs_raw'] = {mode: self._get_data(f'obs_raw@{mode}', curr_index) for mode in self.observation_modes}
        outs['obs_raw_next'] = {mode: self._get_data(f'obs_raw@{mode}', next_index) for mode in self.observation_modes}
        outs['action'] = self.valid_actions[idx]
        outs['reward'] = self.valid_reward_values[idx]
        if self._is_yaw_angle:
            outs['task_yaw_angle'] = self._get_data(f'obs_raw@task_yaw_angle', curr_index)
        return outs


class PolicyDataset(BaseDataset):
    """Raw observations and actions of every recorded step, for behavior cloning.

    Each item has ``obs_raw`` (a mapping from observation mode to array) and
    ``action``. Items are read from the in-memory cache, so ``preload`` must be
    set to index the dataset; with ``preload=False`` only the length and the
    stored statistics are available.
    """

    def __init__(
        self,
        hdf5_path: str,
        observation_modes: List[str],
        portion: float = 1.0,
        preload: bool = True,
    ):
        """Initialize a raw-observation policy dataset.

        Args:
            hdf5_path: Path to a processed HDF5 dataset.
            observation_modes: Raw observation modes to include in samples.
            portion: Fraction of recorded time steps to expose.
            preload: Whether to preload observations and actions.
        """
        super().__init__(hdf5_path, portion=portion)

        self.observation_modes = observation_modes

        if preload:
            print("Pre-loading dataset.")

            # Load raw observations.
            for mode in observation_modes:
                self._preload("data", f'obs_raw@{mode}')

            # Load actions.
            self._preload("data", "action")

            # Close the file after pre-loading.
            print("Pre-loading finished.")

        self.close()

        # Get dataset for training.
        for k, v in self._cache.items():
            print(f"Cached dataset: {k}, shape: {v.shape}")

        # Reset the length for policy training.
        self.length = self.num_used_steps * self.num_envs

    def __getitem__(self, idx: int):
        """Return a dataset sample.

        Args:
            idx: Sample index.

        Returns:
            Dataset item at the requested index.
        """
        # Get the idx pairs.
        env_idx = idx % self.num_used_steps
        idx = idx // self.num_used_steps
        step_idx = idx
        data_idx = (env_idx, step_idx)

        # Get the raw observations and actions.
        obs_raw = {}
        for mode in self.observation_modes:
            obs_raw[mode] = self._cache[f"data@obs_raw@{mode}"][data_idx]

        # Get the raw actions.
        action = self._cache[f"data@action"][data_idx]

        return {
            'obs_raw': obs_raw,
            'action': action
        }


class PolicyFeatureDataset(Dataset):
    """In-memory behavior-cloning dataset of group-transformed features.

    The observation extractor (and the action constructor, if given) is run
    once over an :class:`PolicyDataset`. Each item maps the feature names
    produced by those modules (and ``action`` when there is no action
    constructor) to arrays.
    """

    def __init__(
        self,
        policy_dataset: Dataset,
        obs_extractor: torch.nn.Module,
        action_constructor: torch.nn.Module,
        batch_size: int = 256,
    ):
        """Materialize the group-transformed features of a policy dataset.

        Args:
            policy_dataset: Source raw-observation policy dataset.
            obs_extractor: Module that builds observation features for each
                group element.
            action_constructor: Optional module that transforms actions for each
                group element.
            batch_size: Batch size used while materializing the latent dataset.
        """
        super().__init__()

        # Get the raw dataset.
        self.raw_dataset = policy_dataset
        self.dataloader = torch.utils.data.DataLoader(
            self.raw_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            drop_last=False,
        )

        # Get all the observation features under different group members.
        self.obs_g_feature_extractor = obs_extractor
        self.action_constructor = action_constructor

        # Build feature dataset.
        self.dataset = {"action": []}
        for batch in tqdm(self.dataloader, desc="Building policy feature dataset"):

            # Get group observation features.
            obs_raw = batch['obs_raw']
            obs_g_feature = self.obs_g_feature_extractor(obs_raw)
            for k, v in obs_g_feature.items():
                if k not in self.dataset:
                    self.dataset[k] = []
                self.dataset[k].append(to_numpy(v))

            # Get the action under different transformations.
            if self.action_constructor is not None:
                action = batch['action']
                action_feature = self.action_constructor(action)
                for k, v in action_feature.items():
                    if k not in self.dataset:
                        self.dataset[k] = []
                    self.dataset[k].append(to_numpy(v))
            else:
                action = batch['action']
                self.dataset["action"].append(to_numpy(action))

        # Concatenate all features.
        for k in self.dataset.keys():
            self.dataset[k] = np.concatenate(self.dataset[k], axis=0)
            print(f"Dataset {k} shape: {self.dataset[k].shape}")
        self._length = self.dataset["action"].shape[0]

    def __len__(self):
        """Return the number of available samples.

        Returns:
            Number of items in the dataset or wrapper.
        """
        return self._length

    def __getitem__(self, idx: int):
        """Return a dataset sample.

        Args:
            idx: Sample index.

        Returns:
            Dataset item at the requested index.
        """
        return {
            k: self.dataset[k][idx] for k in self.dataset.keys()
        }
