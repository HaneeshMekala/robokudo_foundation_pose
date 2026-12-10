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

    # fewer triangles, for faster rendering in FoundationPose -> plane/colored_low/
    python colorize_stl.py plane --max-faces 8000 --out colored_low

With --max-faces, every mesh with more triangles than that is simplified by
quadric edge collapse (Open3D) down to that many; smaller meshes are kept as
they are.  The same is done for MuJoCo in semantic_digital_twin's multi_sim
adapter ('_within_face_limit').  For each simplified mesh the script prints how
far the new surface lies from the original and how much the bounding box
changed, since ColorBlobDetector matches parts against the original extents.
The solid-colour texture cannot be distorted by this: every vertex samples the
same texel.
"""
import argparse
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

# warn when simplification moves the surface or the bounding box further than this (metres)
MAX_SURFACE_ERROR = 0.001
MAX_EXTENT_CHANGE = 0.0005


def decimate(mesh: trimesh.Trimesh, max_faces: int) -> trimesh.Trimesh:
    """Quadric edge-collapse simplification down to 'max_faces' triangles."""
    import open3d as o3d   # only needed with --max-faces

    o3d_mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),
                                         o3d.utility.Vector3iVector(mesh.faces))
    simplified = o3d_mesh.simplify_quadric_decimation(target_number_of_triangles=max_faces)
    simplified.remove_degenerate_triangles()
    simplified.remove_unreferenced_vertices()
    # process=True merges duplicates again and recomputes smooth vertex normals
    return trimesh.Trimesh(np.asarray(simplified.vertices), np.asarray(simplified.triangles), process=True)


def surface_error(original: trimesh.Trimesh, simplified: trimesh.Trimesh, samples: int = 20000) -> tuple:
    """Distance between the two surfaces in metres: (mean, max) over points sampled on both.

    Measured in both directions, so a feature that vanished (original -> simplified)
    and a bulge that appeared (simplified -> original) are both caught.
    """
    import open3d as o3d

    def distances(points: np.ndarray, target: trimesh.Trimesh) -> np.ndarray:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(target.vertices, o3d.core.float32),
                            o3d.core.Tensor(target.faces, o3d.core.uint32))
        return scene.compute_distance(o3d.core.Tensor(points, o3d.core.float32)).numpy()

    there = distances(original.sample(samples), simplified)
    back = distances(simplified.sample(samples), original)
    both = np.concatenate([there, back])
    return float(both.mean()), float(both.max())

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
    parser = argparse.ArgumentParser(description="Convert STL meshes into coloured OBJ/PLY meshes.")
    parser.add_argument("folder", nargs="?", type=Path, default=Path(__file__).resolve().parent,
                        help="folder with the STL files (default: this script's folder)")
    parser.add_argument("--max-faces", type=int, default=None,
                        help="simplify meshes with more triangles than this down to it (default: keep all)")
    parser.add_argument("--out", default="colored",
                        help="output folder name inside FOLDER (default: colored)")
    args = parser.parse_args()

    plane_dir = args.folder
    unknown = sorted(p.stem for p in plane_dir.glob("*.stl") if p.stem not in PART_COLORS)
    if unknown:
        print(f"no colour defined, skipped: {', '.join(unknown)}")
    out_root = plane_dir / args.out

    for name, rgb in PART_COLORS.items():
        stl = plane_dir / f"{name}.stl"
        if not stl.exists():
            continue
        # merge duplicated STL vertices so the mesh is indexed and smooth-normal'd
        mesh = trimesh.load(stl, force="mesh", process=True)
        mesh.apply_scale(PART_SCALE.get(name, 1.0))

        if args.max_faces and len(mesh.faces) > args.max_faces:
            original = mesh
            mesh = decimate(original, args.max_faces)
            mean_err, max_err = surface_error(original, mesh)
            extent_change = float(np.abs(mesh.extents - original.extents).max())
            warn = mean_err > MAX_SURFACE_ERROR or extent_change > MAX_EXTENT_CHANGE
            print(f"{name:29s} simplified {len(original.faces)} -> {len(mesh.faces)} faces; "
                  f"surface error mean {mean_err * 1000:.3f} mm, max {max_err * 1000:.2f} mm; "
                  f"bounding box changed by {extent_change * 1000:.2f} mm"
                  + ("   <-- check this one, or raise --max-faces" if warn else ""))

        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        write_obj(mesh, rgb, out_dir, name)
        write_ply(mesh, rgb, out_dir, name)
        print(f"{name:29s} rgb={rgb}  size_cm={np.round(mesh.extents * 100, 2).tolist()}  verts={len(mesh.vertices):6d} faces={len(mesh.faces):6d}  -> {out_dir}")


if __name__ == "__main__":
    main()
