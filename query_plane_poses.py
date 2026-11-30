"""Query the plane-parts pipeline for poses and check them against the table.

The plane counterpart of 'query_cube_poses.py'.  It sends a
'robokudo_msgs/action/Query' goal to '/robokudo/query', prints the 'PoseStamped'
returned for every detected part, and checks it:

  * position of the mesh origin *and* of the part's centre in the 'table' frame
    (the plane meshes are not centred on their origin - the rear wing's origin
    sits 3 cm off its centre - so both are shown);
  * the height the origin should have if the part lies loose on the table,
    worked out from the mesh vertices and the estimated orientation - the
    difference is the estimator's vertical error;
  * which mesh axis points up, its tilt, and the yaw of the part's long axis.

Start the pipeline in query mode, then run this in a second terminal:

    PLANE_QUERY_DRIVEN=1 ros2 run robokudo_ros main _ae=demo_plane_parts _ros_pkg=robokudo_foundation_pose
    ros2 bag play data/everything2 --loop          # or the live camera

    source env_fp_tracy.sh
    python query_plane_poses.py                    # one query
    python query_plane_poses.py --repeat 10        # repeatability over 10 queries
    python query_plane_poses.py --only top_wing    # report just these parts

Labels that colour + size cannot tell apart are marked: the two wings, the
propeller and chassis, and the two rear wheels may come back swapped (see
demo_plane_parts.py).  Two front wheels are numbered front_wheel#1/#2 in order
of their table x position.
"""

from __future__ import annotations

import argparse
import math
import os
import os.path as osp
import time
from collections import defaultdict

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException

from query_cube_poses import CubePoseQuery, summarise


ROOT = osp.dirname(osp.abspath(__file__))

# classname -> the part whose label it can be swapped with
LOOKALIKES = {
    "top_wing": "bottom_wing", "bottom_wing": "top_wing",
    "propeller": "chassis", "chassis": "propeller",
    "rear_wheel_left": "rear_wheel_right", "rear_wheel_right": "rear_wheel_left",
}


def mesh_folder(classname: str) -> str:
    """'rear_wheel_left' -> 'RearWheelLeft', the folder name colorize_stl.py writes."""
    return "".join(word.capitalize() for word in classname.split("_"))


class PlanePoseQuery(CubePoseQuery):
    def __init__(self, action: str, table_frame: str, mesh_dir: str):
        try:
            super().__init__(action, table_frame, mesh_dir, node_name="query_plane_poses")
        except TypeError:
            # an older query_cube_poses.py without 'node_name': the node is then
            # called 'query_cube_poses', which only matters in 'ros2 node list'
            super().__init__(action, table_frame, mesh_dir)
        self._meshes = {}

    def mesh(self, classname: str):
        """(convex hull vertices, extents, bounding-box centre) of the part's mesh, or None."""
        if classname not in self._meshes:
            folder = mesh_folder(classname)
            path = osp.join(self.mesh_dir, folder, f"{folder}.obj")
            if osp.exists(path):
                import trimesh
                mesh = trimesh.load(path, force="mesh")
                # the hull has the same lowest point in every orientation, with far fewer vertices
                hull = np.asarray(mesh.convex_hull.vertices, dtype=float)
                self._meshes[classname] = (hull, np.asarray(mesh.extents, dtype=float),
                                           np.asarray(mesh.bounds.mean(axis=0), dtype=float))
            else:
                self._meshes[classname] = None
        return self._meshes[classname]

    def report(self, designator, samples, label=None) -> None:
        name = designator.type or "?"
        label = label or name
        lookalike = LOOKALIKES.get(name)
        print(f"\n  {label}" + (f"   (label may be swapped with {lookalike})" if lookalike else ""))

        if not designator.pose:
            print("    detected, but no pose - FoundationPose produced nothing for it")
            return

        ps = designator.pose[0]
        p, q = ps.pose.position, ps.pose.orientation
        source = designator.pose_source[0] if designator.pose_source else "?"

        # exactly what a client receives
        print(f"    frame_id           : {ps.header.frame_id}   (stamp {ps.header.stamp.sec} s, source {source})")
        print(f"    position (origin)  : x={p.x:+.4f}  y={p.y:+.4f}  z={p.z:+.4f}  m")
        print(f"    orientation (xyzw) : [{q.x:+.4f} {q.y:+.4f} {q.z:+.4f} {q.w:+.4f}]")

        try:
            pose = self.in_table_frame(ps)
        except Exception as error:   # TF missing - still show the raw answer
            print(f"    no transform to '{self.table_frame}': {type(error).__name__}")
            return

        rotation, t = pose[:3, :3], pose[:3, 3]
        print(f"    origin in '{self.table_frame}'   : x={t[0]:+.4f}  y={t[1]:+.4f}  height={t[2]:+.4f}  m")

        up = int(np.argmax(np.abs(rotation[2, :])))
        tilt = math.degrees(math.acos(min(1.0, abs(rotation[2, up]))))

        mesh = self.mesh(name)
        yaw = float("nan")
        centre = t
        if mesh is None:
            print(f"    (no mesh found under {self.mesh_dir}/{mesh_folder(name)}/ - skipping the table checks)")
        else:
            hull, extents, bbox_centre = mesh
            centre = rotation @ bbox_centre + t
            print(f"    centre in '{self.table_frame}'   : x={centre[0]:+.4f}  y={centre[1]:+.4f}  height={centre[2]:+.4f}  m")

            # lying loose on the table, the lowest mesh point touches it
            expected = -float((hull @ rotation.T)[:, 2].min())
            print(f"    expected height    : {expected:+.4f} m for the origin if resting on the table"
                  f"   -> vertical error {1000 * (t[2] - expected):+.1f} mm")

            horizontal = [i for i in range(3) if i != up]
            long_axis = max(horizontal, key=lambda i: extents[i])
            square = abs(extents[horizontal[0]] - extents[horizontal[1]]) < 0.005
            period = 90.0 if square else 180.0
            yaw = math.degrees(math.atan2(rotation[1, long_axis], rotation[0, long_axis]))
            yaw = (yaw + period / 2) % period - period / 2
            footprint = "square footprint, " if square else ""
            print(f"    upward mesh axis   : {'xyz'[up]}   (tilted {tilt:.1f} deg from vertical)")
            print(f"    yaw of long axis   : {yaw:+.1f} deg   (mesh {'xyz'[long_axis]},"
                  f" {100 * extents[long_axis]:.1f} cm; {footprint}folded modulo {period:.0f} deg)")

        samples[label].append((*centre, yaw))

    def table_x(self, designator) -> float:
        """For ordering several parts with the same label; inf if it cannot be placed."""
        try:
            return float(self.in_table_frame(designator.pose[0])[0, 3])
        except Exception:
            return math.inf


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeat", type=int, default=1, help="number of queries to send")
    parser.add_argument("--only", nargs="+", metavar="PART", help="report only these classnames")
    parser.add_argument("--action", default="/robokudo/query", help="query action name")
    parser.add_argument("--table-frame", default="table",
                        help="frame whose origin is on the tabletop (default: table)")
    parser.add_argument("--mesh-dir", default=os.environ.get("PLANE_MESH_DIR", osp.join(ROOT, "plane", "colored")),
                        help="folder with '<Part>/<Part>.obj' (default: $PLANE_MESH_DIR or plane/colored)")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="seconds to wait per query (estimating ~11 parts takes a while)")
    args = parser.parse_args()

    rclpy.init()
    node = PlanePoseQuery(args.action, args.table_frame, args.mesh_dir)
    try:
        if not node.client.wait_for_server(timeout_sec=5.0):
            raise SystemExit(f"'{args.action}' is not available - is the pipeline running with PLANE_QUERY_DRIVEN=1?")

        samples = defaultdict(list)
        for i in range(args.repeat):
            began = time.time()
            result = node.query(args.timeout)

            by_name = defaultdict(list)
            for designator in result.res:
                if not args.only or designator.type in args.only:
                    by_name[designator.type or "?"].append(designator)

            found = sum(len(d) for d in by_name.values())
            print(f"\nquery {i + 1}/{args.repeat}: {found} part(s) in {time.time() - began:.1f} s"
                  f"   [{', '.join(sorted(by_name)) or 'none'}]")

            for name in sorted(by_name):
                designators = by_name[name]
                if len(designators) == 1:
                    node.report(designators[0], samples)
                    continue
                # several of the same part: number them by position so they stay apart across queries
                for k, designator in enumerate(sorted(designators, key=node.table_x), start=1):
                    node.report(designator, samples, label=f"{name}#{k}")

        if args.repeat > 1:
            summarise(samples)
    except (KeyboardInterrupt, ExternalShutdownException):
        print("\ninterrupted")
    except RuntimeError as error:
        raise SystemExit(f"query failed: {error}")
    finally:
        node.tf_listener.unregister()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
