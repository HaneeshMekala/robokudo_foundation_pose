# Plane parts pipeline: 6D poses for the Battat toy plane

This pipeline finds the parts of the Battat "Little Mechanic" toy plane in an RGB-D image and estimates a
6D pose for each one with FoundationPose. It works on a live camera or on a recorded ROS 2 bag, and it
answers RoboKudo queries.

Related documents:
- [README_colored_meshes.md](README_colored_meshes.md): how the coloured part meshes were made.
- [RUNNING.md](RUNNING.md): the Tracy environment and the cube demo.

---

## 1. How it works

```
camera or ros2 bag play
  └─ CollectionReaderAnnotator   colour + registered depth + camera_info → CAS
      └─ ColorBlobDetector       one colour group at a time: HSV threshold → blobs
      │                          measure each blob's size in metres from depth
      │                          → match against the CAD sizes of that colour's parts
      │                          → mask + class name per part
      └─ FoundationPoseAnnotator mask + depth + mesh → 6D pose per part
          └─ GenerateQueryResult one ObjectDesignator per part (query mode only)
```

FoundationPose doesn't find objects by itself. It needs a mask and a class for every part, and the
`ColorBlobDetector` provides both. A part with no mask gets no pose.

### Parts and class names

The class names follow the Battat parts list (`plane_parts.jpeg`). The meshes are in
`plane/colored/<Part>/<Part>.obj` and are in **metres**.

| Id | Class | Sheet letter | Colour group | Detected? |
|---|---|---|---|---|
| 0 | `front_wheel` (2 per plane) | a | black | yes |
| 1 | `top_wing` | b | green | yes |
| 2 | `bottom_wing` | c | green | yes |
| 3 | `rear_wheel_left` | d | black | yes |
| 4 | `rear_wheel_right` | d | black | yes |
| 5 | `window` | e | — | no: clear plastic has no colour to threshold |
| 6 | `propeller` | f | yellow | yes |
| 7 | `motor_grill` | g | black | yes |
| 8 | `upper_body` | h | red | yes |
| 9 | `under_body` | i | red | yes |
| 10 | `rear_wing` | j | yellow | yes |
| 11 | `chassis` | k | yellow | yes |

---

## 2. Files

| File | What it is |
|---|---|
| `robokudo_foundation_pose/.../descriptors/analysis_engines/demo_plane_parts.py` | The pipeline (analysis engine): parts, colour bands, settings |
| `robokudo_foundation_pose/.../annotator/color_blob_detector.py` | The detector that makes the masks |
| `robokudo_foundation_pose/.../annotator/foundation_pose_annotator.py` | The FoundationPose annotator |
| `query_plane_poses.py` | Sends a query and checks the returned poses against the table |
| `check_bags.py` | Checks recordings before they're used |
| `colorize_stl.py`, `plane/colored/` | Makes the coloured meshes, and the meshes themselves |
| `data/<bag>/` | Recordings: `everything*`, `top_wing*`, `bottom_wing*`, `top_bottom_wings*`, `all_wheels*`, `chassis*`, `board` (empty board) |

The model weights `weights/*/model_best.pth` and the bags (`*.mcap`) are excluded by `.gitignore`, so they
have to be copied to each machine separately.

---

## 3. Commands

### 3.1 Environment, in every terminal

**Laptop (or any machine with the `robokudo` virtualenv):**
```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
workon robokudo                  # activate the venv last
cd ~/Documents/Acramly_Forked/robokudo_foundation_pose
```

**Tracy:**
```bash
cd /home/tracy/robokudo_foundation_pose
source env_fp_tracy.sh
```

### 3.2 One-time: register the package with ROS

```bash
ln -s <repo>/robokudo_foundation_pose ~/ros2_ws/src/robokudo_foundation_pose
cd ~/ros2_ws
python3 -m colcon build --merge-install --symlink-install --packages-select robokudo_foundation_pose
```
Rebuild after **adding** a file. Edits to existing files take effect immediately because of
`--symlink-install`. During the build, colcon prints `ERROR listing git files failed` from
`setuptools_scm`. That message is harmless.

### 3.3 Check a recording before using it

```bash
python3 check_bags.py data/                     # every bag
python3 check_bags.py data/everything           # one bag
python3 check_bags.py data/ --out bag_check     # where preview images go
```
Run it with the ROS Python (after `source /opt/ros/jazzy/setup.bash`), not inside a venv that lacks
`rosbag2_py`. For each bag it checks:
- depth is registered to colour (same size and frame);
- depth is in millimetres (`16UC1`);
- how much of the depth is valid;
- colour and depth are in sync;
- dropped frames and backward clock jumps;
- `camera_info` is present and matches the image;
- `tf_static` contains the camera frame.

Each bag also gets `bag_check/<bag>.jpg` (colour with the depth edges drawn on it, next to the depth
image). **Look at it:** the script can't tell whether the parts are actually in view.

### 3.4 Run on a recording, answering queries

```bash
# Terminal 1: the pipeline. Wait for "Running AE named 'demo_plane_parts'".
PLANE_QUERY_DRIVEN=1 ros2 run robokudo_ros main _ae=demo_plane_parts _ros_pkg=robokudo_foundation_pose

# Terminal 2: the recording
ros2 bag play data/everything --loop

# Terminal 3: ask for poses
python query_plane_poses.py --timeout 180            # one query
python query_plane_poses.py --repeat 10              # repeatability over 10 queries
python query_plane_poses.py --only top_wing chassis  # only these parts
```

- **First query:** it includes warm-up and took about 90 s on the laptop's RTX 4050. Later ones are faster.
  The default `--timeout` of 60 s is too short for the first query.
- **Blank visualiser:** in query mode the pipeline does nothing until a query arrives, so the
  visualiser windows stay blank until then. That's normal.

### 3.5 Run continuously (tuning, watching the overlay)

Leave out `PLANE_QUERY_DRIVEN=1`. The pipeline then processes frame after frame and the visualiser
shows the detector's overlay. There's no query interface in this mode.
```bash
ros2 run robokudo_ros main _ae=demo_plane_parts _ros_pkg=robokudo_foundation_pose
```

### 3.6 Live camera (Tracy)

Same as 3.4, with the Orbbec driver in place of `ros2 bag play`. Depth must be registered to colour:
```bash
ros2 launch orbbec_camera <your_camera>.launch.py depth_registration:=true
```
Don't run the camera driver and a bag at the same time: both publish on `/camera/...`.

### 3.7 What `query_plane_poses.py` reports

For every part:
- the pose exactly as a client receives it (frame, position of the mesh origin, quaternion);
- the mesh origin and the part's centre in the `table` frame. The plane meshes aren't centred on their
  origin, so both are shown;
- **vertical error:** the estimated height minus the height the part would have lying on the table,
  computed from the mesh's lowest point. A few millimetres is good;
- the upward mesh axis, its tilt, and the yaw of the long axis;
- a warning on labels that can be swapped with a lookalike part (see section 6).

Two front wheels are reported as `front_wheel#1` and `#2`, numbered by their x position on the table.

---

## 4. Settings in `demo_plane_parts.py`

| Setting | Value | Meaning |
|---|---|---|
| `MESH_DIR` | `<repo>/plane/colored`, or `$PLANE_MESH_DIR` | Found automatically from the file's own location |
| `HSV_RANGES` | see the file | One entry per colour group. **Tuned for Tracy's camera over the cork board.** Retune for other lighting or backgrounds. |
| `IGNORE_REGIONS` | `[(240, 150, 1400, 420)]` | Image area of the fixed fixture row. **Only valid for this camera view.** |
| `EXTENT_MATCH_TOLERANCE` | 0.02 m | How far a blob's measured size may be from the CAD size |
| `MIN_PIXEL_AREA` | 800 px | Smaller blobs are ignored |
| `MAX_OBJECT_DISTANCE` | 1.2 m | Blobs further away are treated as background |
| `MAX_INSTANCES` | `{0: 2}` | Two front wheels |
| `QUERY_DRIVEN` | from `PLANE_QUERY_DRIVEN=1` | Query mode on or off |
| `est_batch_size` | 64 | Lower it to 32 if the GPU runs out of memory (the laptop has 6 GB) |

---

## 5. Changes and why they were made

### 5.1 `color_blob_detector.py`

All new options are **off by default**, so the cube demos (`demo_colored_cubes`, `demo_tracy_cubes_live`)
behave exactly as before.

| Change | Why |
|---|---|
| `object_colors`: each colour is segmented separately, and a blob is compared only with the parts of its own colour | The original merged all colour bands into one mask. Touching parts of different colours, or a part on a same-coloured board, became one blob that matched nothing. |
| `object_max_instances` | The plane has two identical front wheels. The original allowed one detection per part. |
| `assign_one_to_one` | With lookalike parts (the two wings), both blobs now get a label instead of one being dropped. |
| `ignore_regions` | The black bolts on the fixture at the far edge of the board measure like a rear wheel (41 × 28 mm) and caused a false `rear_wheel_left` in almost every bag. Blobs centred in these image rectangles are skipped. |
| `CAM_INTRINSIC_VIEW` lookup | Newer RoboKudo renamed `CASViews.CAM_INTRINSIC` to `CAMERA_INTRINSIC` (same key, same data), and every frame crashed. The code uses whichever name exists. |
| Unique hypothesis ids (`0`, `0_1`, …) | Two front wheels used to get the same id. |

### 5.2 `demo_plane_parts.py` (new)

| Change | Why |
|---|---|
| Parts, class names and colour groups from the parts sheet | One mesh per part, named after the sheet |
| Colour bands retuned on the recordings | The first bands came from a phone photo. Their yellow band also took in the cork board, so every part lying on it merged into one blob. On Tracy that gave **zero detections without an error**. The new yellow band takes only pixels brighter (V ≥ 195) or more saturated (S ≥ 145) than the board (H 18–19, S 100–125, V 165–185). |
| Second green band for glare | A near-white glare strip cut wings in two, and both halves were rejected. |
| `IGNORE_REGIONS` | Removes the false wheel from the fixture bolts (see 5.1) |
| `PLANE_QUERY_DRIVEN` environment variable | Switches query mode without editing the file |
| Mesh folder found from the repository | The old fallback was Tracy's hard-coded path, which crashed on other machines with `string is not a file`. |
| `CrDescriptorFactory` import with fallback | Newer RoboKudo moved it to `robokudo.descriptors.factories.cr_descriptor_factory` (same API) |
| Only the 11 detectable meshes are loaded | The window never gets a mask |

### 5.3 Other files

| File | Change | Why |
|---|---|---|
| `foundation_pose_annotator.py` | `CAM_INTRINSIC_VIEW` lookup | Same RoboKudo rename as 5.1 |
| `run_cubes_offline.py` | `CAM_INTRINSIC_VIEW` lookup | Same |
| `query_plane_poses.py` | New | Query client for the plane, based on `query_cube_poses.py` |
| `query_cube_poses.py` | Optional `node_name` argument | So the two clients have separate ROS node names. Behaviour is unchanged. |
| `check_bags.py` | New | Recording checks (section 3.3) |
| `README_colored_meshes.md` | Units corrected | The STLs are in **metres**, not millimetres. A scale of `0.001` would make every pose wrong without an error. |

### 5.4 Outside this repository (laptop)

| Where | Change | Why |
|---|---|---|
| `~/ros2_ws/src/cram_ros2_packages` | Updated to upstream, `robokudo_ros` rebuilt | The old `robokudo_ros` entry point failed with `has no attribute 'main'`, which upstream had already fixed in commit `7bd5e04`. |
| `robokudo` venv | `uv sync --active --inexact` in the CRAM checkout | An old PyPI `krrood` broke `import robokudo` (`No module named 'krrood.symbol_graph'`) |
| `robokudo` venv | Installed NumPy-2 builds of `bottleneck` and `numexpr` | The apt copies are built against NumPy 1.x and printed import errors through pandas |
| `robokudo` venv | Added `site-packages/mpl_toolkits_venv_first.pth` | The apt Matplotlib preloaded an old `mpl_toolkits` (the "Unable to import Axes3D" warning) |

The package list from before these changes is saved in `~/robokudo_venv_freeze_before_numpy_downgrade.txt`.

---

## 6. Results on the recordings

### Detection

Tested offline on the middle frame of every bag in `data/`:

| Bags | Result |
|---|---|
| `everything`, `everything2` | 12 and 11 parts. Body halves, the grill and both front wheels are labelled correctly. |
| `top_wing*`, `top_bottom_wings*` | Every wing found |
| `bottom_wing*` | Found every time, but labelled `top_wing` in 2 of 4 |
| `all_wheels*` | Front wheels right. In `all_wheels2` one rear wheel is labelled `motor_grill`. |
| `chassis*` | Found, but labelled `rear_wing` in `chassis` |
| `board` | Nothing (correct) |

The toy drill, the bolts and the clear window are not detected, which is correct.

### Poses (`everything`, one query, laptop)

| Part | Vertical error |
|---|---|
| wings, upper_body | ≤ 1.6 mm |
| wheels, under_body | 4–7 mm |
| motor_grill, propeller | ~10–11 mm |
| chassis | −26 mm (wrong: its label was swapped with the propeller's) |
| rear_wing | −71 mm (wrong: cause not confirmed) |

Most flat-lying parts also show a 7–9° tilt. That points to the `table` frame being slightly tilted
relative to the board, rather than to the poses themselves.

### Known limits

Colour plus size can't always tell these apart, so their labels may come out swapped:
- **`top_wing` and `bottom_wing`:** same colour and size. The meshes are nearly identical, so the pose
  is still fine.
- **`propeller`, `chassis` and `rear_wing`:** same pale yellow and similar size. A swap here gives a
  wrong pose, because the shapes differ. Propeller and chassis have the same footprint, so the
  detector also compares their height above the table (`OBJECT_HEIGHTS` in the demo: propeller flat,
  ~13 mm measured; chassis ~25–29 mm). On all 57 test frames (3 per bag) both get the right label.
- **`rear_wheel_left` and `rear_wheel_right`:** same size.
- **`front_wheel` (60 mm), `motor_grill` (54 mm) and the rear wheels (40 mm):** only millimetres apart
  in size.

Parts that touch, or a fully assembled plane, merge into one blob that matches nothing. Your
teammate's NOCTIS masks, or a shape check on the yellow parts, would fix most of these.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `A module that was compiled using NumPy 1.x …` from `cv_bridge` at startup | ROS Jazzy's apt `cv_bridge` is built for NumPy 1.x, and the venv has NumPy 2 | **Harmless.** `cv_bridge` catches it and RoboKudo continues. Don't downgrade NumPy: `opencv-python`, `jax`, `ortools` and `rerun-sdk` in the venv need NumPy 2. |
| `robokudo_ros.scripts.main has no attribute 'main'` | Old `cram_ros2_packages` | `git pull` it and rebuild `robokudo_ros` |
| `cannot import name 'CrDescriptorFactory'` | Newer RoboKudo with an old demo file | Use the current `demo_plane_parts.py` |
| `string is not a file: /home/tracy/.../FrontWheel.obj` | Old demo file with a hard-coded mesh path | Use the current demo, or set `PLANE_MESH_DIR` |
| Every tick logs `CASViews has no attribute 'CAM_INTRINSIC'`, the visualiser is blank, and queries time out | Newer RoboKudo with old annotator files | Use the current `color_blob_detector.py` and `foundation_pose_annotator.py` |
| Runs without errors but **detects nothing** | The original detector (all colours in one mask) with the first demo (photo-based bands): the cork board swallows everything | Use the current versions of **both** files. Check on the machine with: `grep -c ignore_regions <detector>` (0 means the original). |
| `query failed: no answer within 60 s` | The first query includes warm-up, or the pipeline is crashing every tick | Use `--timeout 180`, and read the pipeline terminal for errors |
| Visualiser blank in query mode | Nothing runs until a query arrives | Send a query |
| `ros2 topic hz /camera/depth/image_raw` shows ~2 Hz | The `hz` tool itself is slow with 4 MB images | Not a real problem. Raw delivery is about 24 Hz. |
| CUDA out of memory (laptop) | 6 GB GPU and 11 meshes | Lower `est_batch_size` to 32, or reduce `PARTS` |
| `QFontDatabase: Cannot find font directory` | OpenCV's Qt build ships no fonts | Cosmetic, ignore it |

### Getting a machine up to date

The detector, the demo and the annotator must all be the **current** versions together. Mixing old and new
files gives the errors above, or no detections at all. Commit the files listed in section 5 and
`git pull` on each machine. Copy `plane/colored/`, the weights and the bags separately if they aren't in
git.
