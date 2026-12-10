# Coloured Battat plane meshes for FoundationPose

## 1. What was done

The 12 STL parts in `plane/` had no colour information. The two `.dae` files refer to
`TopWing.bmp` and `UpperBody.bmp`, but those texture files are missing. So the colours were
chosen from a photo of the real toy (`Plane.jpeg`), and the parts were matched to their names
using the Battat parts list (`plane_parts.jpeg`).

Script: [`colorize_stl.py`](colorize_stl.py)

```bash
~/.virtualenvs/robokudo/bin/python colorize_stl.py
```

Output, one folder per part in `plane/colored/<Part>/`:

| File | Purpose |
|---|---|
| `<Part>.obj` + `<Part>.mtl` + `<Part>.png` | Solid-colour texture plus UVs, in the same layout as `robokudo_cad_data/meshes/*/textured.obj` |
| `<Part>.ply` | One RGB colour per vertex |

The geometry and units match the original STLs, which were not modified. **The STLs are in metres** (TopWing is 0.25 m long), not millimetres.

### Colours

| Part | RGB | Real colour |
|---|---|---|
| TopWing, BottomWing | (0, 125, 100) | teal green |
| UpperBody, UnderBody | (215, 40, 30) | red |
| RearWing | (245, 205, 70) | yellow |
| Propeller, Chassis | (240, 220, 140) | pale yellow |
| MotorGrill, FrontWheel, RearWheelLeft, RearWheelRight | (20–25, 20–25, 20–25) | black |
| Window | (205, 220, 230) | clear plastic (approximated as light grey-blue) |

To change a colour, edit `PART_COLORS` in `colorize_stl.py` and run the script again.

### Fewer triangles (`--max-faces`)

The CAD exports are far more detailed than FoundationPose needs. UnderBody alone has 71,910
triangles, and all of them are rendered for every pose hypothesis. `--max-faces N` simplifies every
mesh with more than N triangles down to N, using quadric edge collapse (Open3D). Smaller meshes are
copied unchanged. Write the result to a separate folder, so the full meshes stay as they are:

```bash
~/.virtualenvs/robokudo/bin/python colorize_stl.py plane --max-faces 8000 --out colored_low
PLANE_MESH_DIR=$PWD/plane/colored_low ros2 run robokudo_ros main _ae=demo_plane_parts _ros_pkg=robokudo_foundation_pose
```

For every simplified mesh the script prints how far the new surface lies from the original (mean and
maximum, measured both ways) and how much the bounding box changed. ColorBlobDetector matches
parts against the extents in `demo_plane_parts.py`, which were measured on the full meshes. A line
is marked when the mean error exceeds 1 mm or the box changes by more than 0.5 mm.

Measured on the plane parts (mean / max surface error, largest bounding-box change):

| `--max-faces` | Total triangles (11 parts) | TopWing | UpperBody | UnderBody |
|---|---|---|---|---|
| (none) | 190,309 | – | – | – |
| 8000 | 52,475 | 0.014 / 0.24 mm, 0.11 mm | 0.040 / 0.50 mm, 0.39 mm | 0.027 / 0.26 mm, 0.08 mm |
| 4000 | 32,476 | 0.033 / 0.66 mm, 0.50 mm | 0.089 / 0.94 mm, **0.98 mm** | 0.052 / 0.61 mm, 0.10 mm |
| 2000 | 20,823 | 0.064 / 1.28 mm, **0.73 mm** | 0.179 / 2.27 mm, **1.17 mm** | 0.099 / 0.97 mm, **0.54 mm** |

8000 is safe. 4000 still looks fine apart from UpperBody's box. Whether either makes the pipeline
noticeably faster has to be measured: FoundationPose's networks work on fixed-size crops, and only
the rendering depends on the triangle count.

### Why the OBJ files have a texture image

`make_mesh_tensors` in `robokudo_foundation_pose/Utils.py` (lines 60–61) reads
`mesh.visual.material.image` directly. If an OBJ's `.mtl` file contains only a colour value (`Kd`),
trimesh loads it as `TextureVisuals` with no image, and that line crashes. A 4×4 solid-colour PNG
avoids the crash. Every output file was reloaded with trimesh to check that it has the right
colour and the same face count as its STL.

The bolts and nuts (parts l and m) have no meshes, so they are not included.

## 2. How the FoundationPose pipeline uses these meshes

**Not every part needs to be in the camera view.** "Model-based" means each detected part is
matched to its own mesh.

1. **Setup** (`foundation_pose_annotator.py`, lines 188–207): every mesh in `mesh_files` is loaded
   and prepared once. This step does not use the camera.
2. **Per frame** (`load_detections_from_cas`, lines 256–331): the annotator reads the
   `ObjectHypothesis` entries that an earlier annotator added. It estimates a pose only for entries
   that have a mask and a class mapped to a loaded mesh. It skips the others without an error.
3. **Estimation** (lines 406–423): `register()` runs once for each detected part, using that part's
   mask, RGB image and depth.

Example: if only the TopWing and the Propeller are visible and detected, the pipeline returns two
poses. The other 10 meshes stay loaded but are not used.

**FoundationPose does not find objects by itself.** An earlier detector has to add a mask and a
`Classification` (class id or name) for each part. Two existing examples:

- `demo_multiple_objects.py` uses masks written into the code.
- The cubes demo uses a ColorBlobDetector.

### Things to watch

- **Too little depth data:** if a mask has fewer than 500 pixels with valid depth, `register()`
  does not raise an error. It returns a rough guess with position only and no rotation
  (`estimater.py`, lines 257–263). Small or hidden parts such as the Window, the MotorGrill or a
  covered wheel will produce these unreliable poses without any warning in the output.
- **Parts with the same colour:** colour blobs alone cannot tell apart:
  - the two wings (both green);
  - UpperBody and UnderBody (both red);
  - the wheels and the grill (all black).

  Use a learned detector, or merge these parts into one mesh per colour group.
- **Assembled plane or loose parts:** when the plane is assembled, the parts cover each other and
  many masks are small. For that case, one combined mesh of the whole plane is usually more
  reliable. Separate part meshes work best when the parts lie apart.
- **Units:** the meshes are already in metres, so keep `default_mesh_scale_factor = 1.0`. With the
  wrong scale (e.g. `0.001`), the poses are wrong and no error is raised.

## 3. Detection: colour blobs, one mesh per part

Decided: use the existing `ColorBlobDetector` and keep a separate mesh per part. A NOCTIS-based
detector from a teammate may replace it later.

Pipeline: [`demo_plane_parts.py`](robokudo_foundation_pose/robokudo_foundation_pose/descriptors/analysis_engines/demo_plane_parts.py)

```bash
PLANE_MESH_DIR=<repo>/plane/colored \
ros2 run robokudo_ros main _ae=demo_plane_parts _ros_pkg=robokudo_foundation_pose
```

Class names follow the Battat parts list:

| Id | Class | Sheet | Colour group |
|---|---|---|---|
| 0 | front_wheel (×2) | a | black |
| 1 | top_wing | b | green |
| 2 | bottom_wing | c | green |
| 3, 4 | rear_wheel_left, rear_wheel_right | d | black |
| 5 | window | e | — (not detected) |
| 6 | propeller | f | yellow |
| 7 | motor_grill | g | black |
| 8 | upper_body | h | red |
| 9 | under_body | i | red |
| 10 | rear_wing | j | yellow |
| 11 | chassis | k | yellow |

New `ColorBlobDetector` parameters (the defaults keep the cube demos unchanged):

- `object_colors`: each colour is segmented on its own, so touching parts of different colours do
  not merge, and a blob is only compared with the parts of its colour.
- `object_max_instances`: lets `front_wheel` claim two blobs.
- `assign_one_to_one`: a blob whose best match is already taken falls back to its next match, so
  two green blobs become `top_wing` and `bottom_wing` instead of one being dropped.

Labels that colour and size cannot settle (they may come out swapped):

- `top_wing` and `bottom_wing`: same colour and size. The meshes are nearly identical, so the poses
  are still right.
- `propeller` and `chassis`: same size (0.12 × 0.10 m), and they share the yellow band with
  `rear_wing`, because its saturation overlaps theirs. They are told apart by height above the
  table (`object_heights`): the propeller lies flat (~13 mm), the chassis' fork stands up (~25–29 mm).
- `rear_wheel_left` and `rear_wheel_right`: same size.
- `front_wheel` (60 mm) and `motor_grill` (54 mm) are only 6 mm apart. The tolerance is 2 cm, so
  depth noise can swap them.

The HSV bands were first sampled from `Plane.jpeg` and have since been retuned on the `data/` recordings. See [PLANE_PIPELINE.md](PLANE_PIPELINE.md) for the current pipeline, commands and changes.

## 4. Bolt, nut and holders (`battat/colored/`)

The same script converts the other Battat meshes in `battat/`, using the same output layout
(`<Part>.obj` + `.mtl` + `.png`, and `<Part>.ply`):

```bash
~/.virtualenvs/robokudo/bin/python colorize_stl.py battat
```

The script only converts STLs whose name is in `PART_COLORS`, so running it on `plane` and on `battat`
gives separate results. `battat/plane/*.stl` are identical to `plane/*.stl`, so their coloured versions
are the ones in `plane/colored/`. The `battat/convention/` copies (renamed and reoriented) were not
converted.

The colours were sampled from photos of the lab board and of the parts in hand. All outputs are in **metres**. `blauer_bit`, `hex_cup_part` and `schraube` were exported in millimetres; `PART_SCALE` in `colorize_stl.py` converts them. Add any new millimetre STL there too.

| Part | Size (cm) | RGB | Real object |
|---|---|---|---|
| Bolt | 4.5 × 2.0 × 2.0 | (150, 150, 148) | grey plastic bolt. **Blue bolts also exist on the board**, so recolour a copy if you need one. |
| Nut | 3.6 × 3.6 × 1.45 | (150, 150, 148) | grey flanged nut |
| BoltHolder | 10 × 5 × 2.5 | (245, 205, 60) | yellow block holding 5 bolts |
| HolderBottomWing | 7 × 9 × 9 | (152, 155, 158) | **grey** fixture: base plate, block and round post |
| HolderTopWing | 7 × 8.3 × 9 | (245, 205, 60) | yellow slotted base with a thin channel |
| HolderUpperBody | 5 × 17 × 4.2 | (245, 205, 60) | yellow long plate with two pegs |
| HolderUnderBody | 5 × 18.5 × 4.8 | (245, 205, 60) | yellow long plate with two pegs |
| Plane_horizontal_holder_tall | 20.3 × 15.3 × 10 | (245, 205, 60) | big yellow fixture with a tall wall |
| HolderWindow | 5 × 5.2 × 3.4 | (245, 205, 60) | not in the photos; yellow assumed |
| Plane_horizontal_holder | 20.3 × 6.7 × 10 | (245, 205, 60) | not in the photos; yellow assumed |
| Airplane_vertical_holder | 12 × 3.5 × 13 | (245, 205, 60) | not in the photos; yellow assumed |
| blauer_bit | 3.1 × 3.1 × 6.65 | (20, 148, 212) | blue Phillips screwdriver bit with a round cup. **STL in mm, scaled to m.** |
| hex_cup_part | 3.0 × 3.0 × 6.7 | (20, 148, 212) | blue part with a hex cup and a round cup on a shaft. **STL in mm, scaled to m.** |
| schraube | 2.3 × 2.3 × 4.4 | (150, 150, 148) | grey bolt with a flanged hex head. **STL in mm, scaled to m.** |

`battat/offsets.txt` gives where the chassis, front wheels, nuts and rear wing sit relative to the
horizontal holder's centre, for placing the parts on a holder.
