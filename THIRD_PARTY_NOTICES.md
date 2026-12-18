# Third-party notices

Unless stated otherwise, the files in this repository are Copyright (c) 2025-2026
The MIRROR authors and released under the MIT License (see [LICENSE](LICENSE)).

The files listed below contain third-party material and keep their original
licenses. The full license texts are in [licenses/](licenses/). Each listed file
also names its source and license in a comment.

## MimicGen: NVIDIA Source Code License (non-commercial use only)

- Project: [NVlabs/mimicgen](https://github.com/NVlabs/mimicgen); upstream paths
  below refer to commit `c0fbff22`.
- Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
- License: NVIDIA Source Code License,
  [licenses/LICENSE-NVIDIA-MimicGen.txt](licenses/LICENSE-NVIDIA-MimicGen.txt).

The following files are derived from MimicGen and were modified by the MIRROR
authors. They are distributed under the NVIDIA Source Code License, which
allows use for non-commercial purposes only (research or evaluation). The MIT
License of this repository does not apply to them.

| File | Upstream file | Changes |
|---|---|---|
| `envs/robosuite/tasks/drawer_close.py` | `mimicgen/envs/robosuite/mug_cleanup.py` | Turned the `MugCleanup` task into the Drawer Closing task: kept the drawer model, its placement and its fixture reset; removed the mug and the task variants; ported the class to the shared `BaseEnv` (robosuite v1.5.1); replaced the reward, the observables and the success test; added the task-yaw rotation and the configurable initial opening. |
| `envs/robosuite/tasks/drawer_open.py` | none (extends `drawer_close.py`) | Drawer Opening task, written by the MIRROR authors as a subclass of `DrawerClose`. It is distributed under the same license as `drawer_close.py`. |
| `envs/robosuite/objects/drawer.py` | `mimicgen/models/robosuite/objects/xml_objects.py` | Kept only `DrawerObject`; the asset path points into this repository instead of the `mimicgen` package; removed unused imports; added docstrings. |
| `envs/robosuite/objects/assets/drawer.xml` | `mimicgen/models/robosuite/assets/objects/drawer.xml` | Added the `handle_site` site on the drawer handle, and the license notice. MimicGen adapted this file from robosuite-task-zoo (see below). |

Only the Drawer Opening and Drawer Closing tasks load these files. The code of
the Cube Dropping and Hammer Lifting tasks and of the MIRROR method does not
import them, so runs on those two tasks use no NVIDIA-licensed code.

## robosuite: MIT License

- Project: [ARISE-Initiative/robosuite](https://github.com/ARISE-Initiative/robosuite),
  v1.5.1 (commit `a071383d`).
- Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and
  Learning Lab.
- License: MIT, [licenses/LICENSE-robosuite.txt](licenses/LICENSE-robosuite.txt).

| File | Upstream files | Changes |
|---|---|---|
| `envs/robosuite/tasks/base.py` | `robosuite/environments/base.py`, `robosuite/environments/manipulation/manipulation_env.py` | Portions adapted: constructor arguments and their documentation, and the structure of the setup methods. The rest is the shared base class of the tasks: task-yaw sampling and rotation, look-at camera placement, the end-effector safe zone, reward terms and success in `info`, and sensor factories. |
| `envs/robosuite/tasks/cube_drop.py` | `robosuite/environments/manipulation/stack.py` | Portions adapted: model loading, staged rewards, references and visualization. The objects (a cube and a pot), the rewards and the success test were changed for the Cube Dropping task. |
| `envs/robosuite/tasks/hammer_lift.py` | `robosuite/environments/manipulation/lift.py` | Portions adapted: model loading, rewards, references and visualization. The object (a hammer), the rewards and the success test were changed for the Hammer Lifting task. |
| `envs/robosuite/tasks/drawer_close.py` | robosuite environment templates | Parts follow robosuite's environment structure. The file as a whole is under the NVIDIA Source Code License (see above). |

`envs/robosuite/objects/hammer.py` subclasses robosuite's
`HammerObject`, which it imports from the installed robosuite package; it
contains no copied robosuite code.

## robosuite-task-zoo: MIT License

- Project: [ARISE-Initiative/robosuite-task-zoo](https://github.com/ARISE-Initiative/robosuite-task-zoo),
  commit `74eab7f`.
- Copyright (c) 2021 ARISE Initiative.
- License: MIT, [licenses/LICENSE-robosuite-task-zoo.txt](licenses/LICENSE-robosuite-task-zoo.txt).

| File | Upstream file | Changes |
|---|---|---|
| `envs/robosuite/objects/pot.py` | `robosuite_task_zoo/models/kitchen/pot_object.py` | Added docstrings; removed unused imports and commented-out lines. The object geometry is unchanged. |
| `envs/robosuite/objects/assets/drawer.xml` | `robosuite_task_zoo/models/kitchen/cabinet.xml` | Adapted by MimicGen and then by the MIRROR authors; the file is under the NVIDIA Source Code License (see above). |

## Gymnasium: MIT License

- Project: [Farama-Foundation/Gymnasium](https://github.com/Farama-Foundation/Gymnasium),
  version 1.2.3.
- Copyright (c) 2016 OpenAI, Copyright (c) 2022 Farama Foundation.
- License: MIT, [licenses/LICENSE-gymnasium.txt](licenses/LICENSE-gymnasium.txt).

| File | Upstream code | Changes |
|---|---|---|
| `mirror/envs/wrappers.py` | `gymnasium.wrappers.MaxAndSkipObservation` (`gymnasium/wrappers/stateful_observation.py`) | Returns the last observation instead of the maximum over the last two frames, averages the rewards over the executed steps instead of summing them, and can return the rendered intermediate frames in `info`. |

## taming-transformers: MIT License

- Project: [CompVis/taming-transformers](https://github.com/CompVis/taming-transformers),
  commit `3ba01b2`.
- Copyright (c) 2020 Patrick Esser and Robin Rombach and Björn Ommer.
- License: MIT, [licenses/LICENSE-taming-transformers.txt](licenses/LICENSE-taming-transformers.txt).

| File | Upstream code | Changes |
|---|---|---|
| `mirror/symmetry/obs_feature_trainer.py`, `ObsFeatureTrainer.calculate_adaptive_weight` | `calculate_adaptive_weight` in `taming/modules/losses/vqperceptual.py` | The layer is always passed in, and the weight is not multiplied by a discriminator weight. |
