#!/usr/bin/env python3
"""Convert colourless Battat STL meshes into coloured meshes.

Every STL in the given folder whose name is in PART_COLORS is converted; others
are skipped.  For every part this writes, under ``<folder>/colored/<Part>/``:
  * ``<Part>.obj`` + ``<Part>.mtl`` + ``<Part>.png``  -- solid-colour texture with UVs,
    the same layout as robokudo_cad_data/meshes/*/textured.obj, so FoundationPose
    loads it through its TextureVisuals path.
  * ``<Part>.ply``                                     -- per-vertex RGB colours.

Plane-part colours were picked from a photo of the real toy (Plane.jpeg); bolt,
nut and holder colours from photos of the lab board.  Geometry is left unchanged;
output is in metres (STLs in other units are scaled via PART_SCALE).

Usage:
    python colorize_stl.py plane          # plane parts  -> plane/colored/
    python colorize_stl.py battat         # bolt, nut, holders -> battat/colored/
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

# RGB colours per part.  Plane parts: sampled by eye from Plane.jpeg.
PART_COLORS = {
    "TopWing":        (0, 125, 100),    # teal green
    "BottomWing":     (0, 125, 100),    # teal green
    "UpperBody":      (215, 40, 30),    # red fuselage
    "UnderBody":      (215, 40, 30),    # red fuselage
    "RearWing":       (245, 205, 70),   # yellow tail
    "Propeller":      (240, 220, 140),  # pale yellow
    "Chassis":        (240, 220, 140),  # pale yellow struts
    "MotorGrill":     (25, 25, 25),     # black
    "FrontWheel":     (20, 20, 20),     # black
    "RearWheelLeft":  (20, 20, 20),     # black
    "RearWheelRight": (20, 20, 20),     # black
    "Window":         (205, 220, 230),  # clear plastic, rendered as light grey-blue

    # Bolt, nut and the 3D-printed holders in battat/, sampled from photos of the
    # lab board (well-lit faces).  The holders not seen in the photos
    # (HolderWindow, Plane_horizontal_holder, Airplane_vertical_holder) are
    # assumed to be printed in the same yellow as the others.
    "Bolt":                         (150, 150, 148),  # grey plastic (blue ones exist too)
    "Nut":                          (150, 150, 148),  # grey plastic, flanged
    "BoltHolder":                   (245, 205, 60),   # yellow print, holds 5 bolts
    "HolderBottomWing":             (152, 155, 158),  # grey print: block + round post
    "HolderTopWing":                (245, 205, 60),   # yellow print: slotted base + channel
    "HolderUpperBody":              (245, 205, 60),   # yellow print: long plate, two pegs
    "HolderUnderBody":              (245, 205, 60),   # yellow print: long plate, two pegs
    "HolderWindow":                 (245, 205, 60),   # yellow print (assumed)
    "Plane_horizontal_holder":      (245, 205, 60),   # yellow print (assumed)
    "Plane_horizontal_holder_tall": (245, 205, 60),   # yellow print: big fixture with wall
    "Airplane_vertical_holder":     (245, 205, 60),   # yellow print (assumed)

    # Second batch (photos of the parts in hand).  These STLs are in millimetres,
    # see PART_SCALE.
    "blauer_bit":                   (20, 148, 212),   # blue Phillips bit with round cup
    "hex_cup_part":                 (20, 148, 212),   # blue: hex cup + round cup on a shaft
    "schraube":                     (150, 150, 148),  # grey bolt with flanged hex head
}

# Scale to metres for STLs exported in other units (default 1.0 = already metres).
# FoundationPose works in metres; a millimetre mesh gives poses 1000x off without
# any error.
PART_SCALE = {
    "blauer_bit":   0.001,
    "hex_cup_part": 0.001,
    "schraube":     0.001,
}

TEX_SIZE = 4  # tiny solid-colour texture; every UV samples its centre


def write_obj(mesh: trimesh.Trimesh, rgb, out_dir: Path, name: str) -> None:
    Image.new("RGB", (TEX_SIZE, TEX_SIZE), tuple(rgb)).save(out_dir / f"{name}.png")

    kd = " ".join(f"{c / 255.0:.6f}" for c in rgb)
    (out_dir / f"{name}.mtl").write_text(
        f"newmtl {name}\n"
        f"Ka 1.000000 1.000000 1.000000\n"
        f"Kd {kd}\n"
        f"Ks 0.000000 0.000000 0.000000\n"
        f"d 1.0\n"
        f"illum 1\n"
        f"map_Kd {name}.png\n"
    )

    v = mesh.vertices
    vn = mesh.vertex_normals
    f = mesh.faces + 1  # OBJ is 1-indexed; v, vt and vn share indices
    lines = [f"mtllib {name}.mtl", f"o {name}"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
    lines += ["vt 0.5 0.5"] * len(v)
    lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vn]
    lines.append(f"usemtl {name}")
    lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in f]
    (out_dir / f"{name}.obj").write_text("\n".join(lines) + "\n")


def write_ply(mesh: trimesh.Trimesh, rgb, out_dir: Path, name: str) -> None:
    colored = mesh.copy()
    colored.visual = trimesh.visual.ColorVisuals(
        colored, vertex_colors=np.tile([*rgb, 255], (len(colored.vertices), 1)).astype(np.uint8)
    )
    colored.export(out_dir / f"{name}.ply")


def main() -> None:
    plane_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    unknown = sorted(p.stem for p in plane_dir.glob("*.stl") if p.stem not in PART_COLORS)
    if unknown:
        print(f"no colour defined, skipped: {', '.join(unknown)}")
    out_root = plane_dir / "colored"

    for name, rgb in PART_COLORS.items():
        stl = plane_dir / f"{name}.stl"
        if not stl.exists():
            continue
        # merge duplicated STL vertices so the mesh is indexed and smooth-normal'd
        mesh = trimesh.load(stl, force="mesh", process=True)
        mesh.apply_scale(PART_SCALE.get(name, 1.0))
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        write_obj(mesh, rgb, out_dir, name)
        write_ply(mesh, rgb, out_dir, name)
        print(f"{name:29s} rgb={rgb}  size_cm={np.round(mesh.extents * 100, 2).tolist()}  verts={len(mesh.vertices):6d} faces={len(mesh.faces):6d}  -> {out_dir}")


if __name__ == "__main__":
    main()
