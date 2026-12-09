# ObjectTracking

Real-time 6-DoF object pose tracking from Intel RealSense RGB-D cameras using **SAM3** for text-prompted detection and segmentation and **FoundationPose** for model-based registration and tracking.

The project supports:

- Standalone tracking with console pose output and optional visualization
- ROS 2 `geometry_msgs/msg/PoseStamped` publishing
- One or more objects observed by one or more cameras
- Batched FoundationPose refinement with shared model weights
- Optional multi-camera pose consensus in a common frame
- Relative camera-extrinsic calibration using a tracked probe
- Symmetry-oriented output-frame corrections for ambiguous objects

> [!IMPORTANT]
> FoundationPose is distributed under the NVIDIA Source Code License included at `FoundationPose/LICENSE`. Its use is limited to non-commercial research or evaluation. Review all bundled component licenses before redistributing or using this project.

<div align="center">
  <img src="demo.gif" alt="Tracking demo" />
  <p><em>Multi-camera view with averaged estimate (after calibration with any 3D-printed object), with consensus for automatic recovery from occlusion and drift.</em></p>
</div>

## Tracking pipeline

1. Load the mesh associated with each requested object.
2. Use the object name as a SAM3 text prompt to detect and segment it.
3. Register the mesh against RGB-D data with FoundationPose to obtain an initial 6-DoF pose.
4. Refine initialized object poses on subsequent frames in a shared GPU batch.
5. Optionally transform camera-frame poses into a common world frame and check multi-camera agreement.
6. Print poses, visualize overlays, or publish camera-specific and fused ROS 2 poses.

SAM3 is used again after a reset or loss of initialization. It is not required for every tracking frame.

## Repository layout

```text
ObjectTracking/
├── config/                         # Consensus and calibration configuration
├── object/                         # Object mesh folders, ignored by Git
├── FoundationPose/                 # Bundled FoundationPose implementation
│   ├── estimater.py
│   ├── requirements.txt
│   └── weights/                    # Download separately, ignored by Git
├── sam3/                           # SAM3 source and package
├── scripts/
│   ├── sam3_view.py                # Interactive segmentation viewer
│   ├── track_object.py             # Standalone tracker
│   ├── track_object_ros.py         # ROS 2 tracker
│   └── calibrate_camera_extrinsics.py
├── utils/
│   ├── tracking_utils.py           # Shared models, camera, mesh, and visualization helpers
│   ├── batch_tracking.py           # Multi-camera and multi-object tracking
│   ├── camera_extrinsics.py        # Robust relative-camera calibration
│   ├── pose_consensus.py           # Common-frame pose consensus
│   └── consensus_tracking.py       # Consensus integration helpers
├── tests/
├── camera_config.yaml.example
├── INTEGRATION.md
├── README_CAMERA_EXTRINSICS.md
└── README_CONSENSUS_SCRIPTS.md
```

## Requirements

- Ubuntu 22.04
- Conda or Miniconda
- Python 3.10 for ROS 2 Humble compatibility
- NVIDIA GPU and a compatible CUDA driver
- Intel RealSense D435 or another supported RGB-D RealSense camera
- ROS 2 Humble only when using `scripts/track_object_ros.py`
- Access to the required SAM3 checkpoint
- FoundationPose scorer and refiner weights

The exact PyTorch, CUDA, and SAM3 requirements may depend on the bundled SAM3 revision. Check `sam3/pyproject.toml` and the bundled SAM3 documentation before selecting wheels.

## Installation

### 1. Clone the project and its submodules

```bash
git clone --recurse-submodules <repository-url> ObjectTracking
cd ObjectTracking
```

If the repository has already been cloned:

```bash
git submodule update --init --recursive
```

### 2. Install Intel RealSense support

Install `librealsense2` using Intel's instructions for your Ubuntu release. Verify that the camera is visible before starting the tracker:

```bash
realsense-viewer
```

Close the viewer before running this project because another process may not be able to claim the device simultaneously.

### 3. Create the environment

```bash
conda create -n objtrack python=3.10 -y
conda activate objtrack
```

### 4. Install PyTorch

Install a PyTorch build compatible with the local NVIDIA driver and the bundled SAM3 revision. For example, if CUDA 12.4 wheels are appropriate for the environment:

```bash
pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu124
```

### 5. Build FoundationPose

```bash
cd FoundationPose
conda install conda-forge::eigen=3.4.0 -y
pip install -r requirements.txt
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
pip install --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git
export CMAKE_PREFIX_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/pybind11/share/cmake/pybind11:$CMAKE_PREFIX_PATH"
bash build_all_conda.sh
cd ..
```

### 6. Install SAM3 and runtime utilities

Obtain access to the checkpoint required by the bundled SAM3 implementation, then install the package from this repository:

```bash
pip install huggingface_hub
python -c "from huggingface_hub import login; login()"
pip install -e ./sam3
pip install scipy psutil transformations ruamel.yaml decord pycocotools warp-lang
```

### 7. Add FoundationPose weights

Download the FoundationPose scorer and refiner checkpoints and arrange them as follows:

```text
FoundationPose/weights/
├── 2023-10-28-18-33-37/     # refiner
└── 2024-01-11-20-02-45/     # scorer
```

Weights are intentionally excluded from version control.

### 8. Verify the environment

```bash
python -c "import pyrealsense2 as rs; ctx = rs.context(); print(f'Found {len(ctx.devices)} device(s)')"
python -c "import sys; sys.path.insert(0, 'FoundationPose'); from estimater import FoundationPose; print('FoundationPose OK')"
python -c "from sam3 import build_sam3_image_model; print('SAM3 OK')"
```

## Object models

Create one folder per tracked object under `object/`. The folder name is both the default SAM3 text prompt and the value passed to `--object` or `--objects`.

```text
object/cup/
├── cup.obj
├── cup.mtl
└── texture_map.png           # optional
```

Use meaningful names such as `cup`, `can`, or `probe`. Mesh geometry must use meters and should have the correct origin and orientation for the pose frame you expect to publish.

## Camera configuration

Copy the example and enter the serial number and optical frame ID for each camera:

```bash
cp camera_config.yaml.example camera_config.yaml
```

```yaml
cameras:
  robotcam:
    serial: "1234567890"
    frame_id: "robotcam_color_optical_frame"
  tablecam:
    serial: "0987654321"
    frame_id: "tablecam_color_optical_frame"
```

Camera names are referenced by `--camera` or `--cameras`. All cameras currently share the command-line image width, height, and frame rate. Capture calls are sequential, so frames from different cameras can be separated by approximately one frame.

## Usage

Run commands from the repository root with the `objtrack` environment active.

### Inspect SAM3 detections

```bash
python scripts/sam3_view.py
```

Enter text prompts in the terminal. Multiple prompts can be comma-separated. Use `clear` to remove prompts and `quit` to exit.

### Standalone tracking

Track one object with the default camera:

```bash
python scripts/track_object.py --object cup
```

Additional examples:

```bash
# Lower the detection threshold
python scripts/track_object.py --object can --confidence 0.3

# Disable the visualization window
python scripts/track_object.py --object cup --no-vis

# Track multiple objects with multiple configured cameras
python scripts/track_object.py \
  --objects cup can \
  --cameras robotcam tablecam
```

`--camera NAME` is retained as a backward-compatible single-camera alias.

### ROS 2 tracking

Source ROS 2 before activating Conda so that the environment can see `rclpy` and generated message packages:

```bash
source /opt/ros/humble/setup.bash
conda activate objtrack
cd /path/to/ObjectTracking
python scripts/track_object_ros.py --object cup
```

For multiple objects and cameras:

```bash
python scripts/track_object_ros.py \
  --objects cup can \
  --cameras robotcam tablecam
```

Inspect published poses from another sourced terminal:

```bash
source /opt/ros/humble/setup.bash
ros2 topic list
ros2 topic echo /object_pose/robotcam/cup
ros2 topic hz /object_pose/robotcam/cup
```

ROS 2 uses DDS discovery, so no `roscore` is required.

### Keyboard controls

| Key | Action |
|---|---|
| `q` or `Esc` | Quit |
| `r` | Clear tracker state and run SAM3 registration again |

## Pose outputs and conventions

FoundationPose returns `camera_T_object`, meaning the object pose expressed in the camera optical frame.

Individual ROS topics default to:

```text
/object_pose/<camera>/<object>
```

Each message contains:

- `position` in meters
- `orientation` as quaternion `(x, y, z, w)`
- `header.frame_id` from the corresponding camera configuration

For a single camera and object, the legacy `--topic` option remains available. Use `--topic-prefix` for multi-camera output naming. The ROS script can also publish images, using the configured image topic directly for one camera and appending the camera name when multiple cameras are active.

## Multi-camera batching

Registration is performed sequentially for each camera-object pair. Once initialized, active poses are refined in a shared GPU batch with one shared SAM3, RefineNet, and ScoreNet model set.

Model-weight VRAM therefore remains approximately constant as cameras or objects are added, while activation memory grows with:

```text
number of cameras x number of objects
```

Without consensus, each output remains in its own camera optical frame and is not fused.

## Relative camera-extrinsic calibration

The optional calibration script estimates every camera pose relative to a selected reference camera by observing the same known probe in their common field of view.

```bash
python scripts/calibrate_camera_extrinsics.py \
  --probe probe \
  --cameras robotcam tablecam \
  --reference-camera robotcam \
  --samples 100 \
  --output config/pose_consensus.yaml
```

Move the probe slowly through varied translations and rotations. Because camera acquisition is sequential, pausing briefly at distinct poses reduces timestamp-related calibration error.

The solver uses robust nonlinear least squares on SE(3), rather than element-wise matrix averaging. The reference camera is fixed to identity and the result is written directly in the schema consumed by pose consensus. Inspect the reported translation and rotation RMSE before using the calibration.

See `README_CAMERA_EXTRINSICS.md` for the mathematical model and detailed options.

## Optional pose consensus

Consensus compares observations of the same object after transforming them into a common frame:

```text
world_T_object = world_T_camera @ camera_T_object
```

Enable it by supplying a consensus configuration to either tracking entry point:

```bash
python scripts/track_object.py \
  --object cup \
  --cameras robotcam tablecam \
  --consensus-config config/pose_consensus.yaml
```

```bash
python scripts/track_object_ros.py \
  --object cup \
  --cameras robotcam tablecam \
  --consensus-config config/pose_consensus.yaml
```

A representative configuration is:

```yaml
world_frame: robotcam_color_optical_frame

consensus:
  translation_tolerance_m: 0.03
  rotation_tolerance_deg: 7.5
  min_cameras: 2
  failures_before_reset: 5
  force_align_axis: null
  auto_correct_forced_axis_twist: false
  flip_whole_along_bb_axis: null

cameras:
  robotcam:
    world_T_camera:
      translation: [0.0, 0.0, 0.0]
      rotation_xyzw: [0.0, 0.0, 0.0, 1.0]
  tablecam:
    world_T_camera:
      translation: [0.25, 0.0, 0.10]
      rotation_xyzw: [0.0, 0.0, 0.0, 1.0]
```

Command-line overrides are available:

```bash
--consensus-translation 0.03
--consensus-rotation-deg 7.5
--consensus-failures 5
--fused-topic-prefix /tracked_pose
```

When consensus is enabled:

- At least the configured minimum number of initialized cameras is required.
- Translation and orientation must both agree within tolerance.
- Several consecutive failures can be required before reset.
- Confirmed disagreement resets every camera-object tracker because two-camera consensus cannot identify which camera is the outlier.
- A fused pose is not published while consensus is failing.
- Translation is averaged arithmetically and rotation is fused by quaternion eigenvector averaging.
- Accepted ROS poses are published under `/object_pose_fused/<object>` by default, using `world_frame` as `header.frame_id`.
- Individual camera topics can be disabled with `--no-publish-camera-poses`.

See `INTEGRATION.md` and `README_CONSENSUS_SCRIPTS.md` for integration details.

### Symmetric-object output controls

The `consensus` section provides optional output-frame corrections:

- `force_align_axis: x | y | z | null` aligns the selected positive object axis across cameras.
- `auto_correct_forced_axis_twist: true` corrects an avoidable 180-degree twist around the forced axis when both remaining axes are reversed.
- `flip_whole_along_bb_axis: x | y | z | null` rotates the complete output frame by 180 degrees about the selected oriented-bounding-box axis and center.

These corrections are applied to visualization and published or printed output. They do not modify FoundationPose's internal tracking state or the raw poses used for the consensus test.

## Testing

Run the test suite from the repository root:

```bash
pytest -q
```

Run a focused calibration test with:

```bash
pytest -q tests/test_camera_extrinsics.py
```

Hardware-dependent end-to-end tracking checks require connected RealSense cameras, model weights, a CUDA-capable GPU, and suitable object meshes.

## Troubleshooting

### Camera is not found or is busy

- Confirm the device appears in `realsense-viewer`.
- Close `realsense-viewer` before starting the tracker.
- Use USB 3 and verify camera permissions and `librealsense2` installation.
- Check that configured serial numbers match connected devices.

### ROS imports fail inside Conda

Source ROS 2 before activating the Conda environment:

```bash
source /opt/ros/humble/setup.bash
conda activate objtrack
```

### FoundationPose extension import fails

- Confirm that PyTorch and CUDA are compatible.
- Reinstall `pybind11` and Eigen in the active environment.
- Re-run `FoundationPose/build_all_conda.sh`.
- Ensure build commands were executed with the intended Python interpreter.

### SAM3 cannot load a checkpoint

- Confirm that access to the checkpoint has been granted.
- Authenticate using `huggingface_hub` if required.
- Check the bundled SAM3 documentation for its expected checkpoint path and dependency versions.

### Poses disagree across cameras

- Verify the `world_T_camera` direction. Do not supply `camera_T_world` unless it is inverted first.
- Inspect calibration translation and rotation RMSE.
- Move the calibration probe slowly and collect diverse poses.
- Confirm that every object mesh uses meters and a consistent object frame.
- Increase `failures_before_reset` to reject isolated bad frames rather than weakening geometric tolerances immediately.

### GPU out of memory

- Reduce the number of simultaneous camera-object pairs.
- Lower image resolution.
- Close other GPU applications.
- Remember that shared weights remain constant, but batched activations grow with cameras times objects.

## Additional documentation

- `INTEGRATION.md`: integrating optional consensus into both trackers
- `README_CAMERA_EXTRINSICS.md`: calibration model, workflow, and quality checks
- `README_CONSENSUS_SCRIPTS.md`: consensus CLI, ROS topics, and symmetry controls
- `FoundationPose/LICENSE`: FoundationPose license and non-commercial-use restriction
- `sam3/LICENSE`: bundled SAM3 license

## License and third-party components

This repository includes or integrates third-party software with separate terms:

- FoundationPose: see `FoundationPose/LICENSE`
- SAM3: see `sam3/LICENSE`
- Other dependencies: consult their respective licenses

Do not assume that a package metadata classifier overrides the text of its included license. The license files themselves are authoritative.
