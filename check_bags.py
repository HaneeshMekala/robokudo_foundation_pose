"""Sanity-check the RGB-D recordings before running FoundationPose on them.

    source /opt/ros/jazzy/setup.bash      # provides rosbag2_py, outside any virtualenv
    python3 check_bags.py data/            # every bag folder under data/
    python3 check_bags.py data/top_wing1   # one bag

Per bag it reports the things that silently break the pipeline:

* depth registered to colour: same resolution and optical frame as the colour
  image, otherwise the masks address the wrong depth pixels (see RUNNING.md)
* depth encoding: 16UC1 in millimetres (32FC1 metres would be read 1000x off)
* valid depth: share of non-zero pixels and the median distance
* colour/depth sync: frame rates, gaps and the time offset between the pairs
* camera_info: present, sized like the colour image, non-zero intrinsics
* tf_static: whether 'camera_color_optical_frame' is in the tree
* frames that fail to decode

It also writes '<out>/<bag>.jpg', the middle colour frame next to its depth
image, so you can see whether the parts are in view and the depth lines up.
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

COLOR_TOPIC = "/camera/color/image_raw/compressed"
DEPTH_TOPIC = "/camera/depth/image_raw"
INFO_TOPIC = "/camera/color/camera_info"
TF_TOPIC = "/tf_static"

PAIR_TOLERANCE_MS = 40.0      # same as extract_all.py
DEPTH_SAMPLES = 15            # depth frames decoded per bag for the statistics
MIN_VALID_DEPTH = 0.5         # warn below this share of valid depth pixels


def stamp_ns(msg):
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def decode_depth(msg):
    dtype = {"16UC1": np.uint16, "mono16": np.uint16, "32FC1": np.float32}.get(msg.encoding)
    if dtype is None:
        return None
    depth = np.frombuffer(bytes(msg.data), dtype=dtype).reshape(msg.height, msg.width)
    if msg.is_bigendian:
        depth = depth.byteswap()
    return depth.astype(np.float32) * (1.0 if dtype is np.float32 else 1e-3)   # metres


def read_bag(path):
    """Deserialize the four topics of a bag folder (or a single .mcap file)."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    keys = {COLOR_TOPIC: "color", DEPTH_TOPIC: "depth", INFO_TOPIC: "info", TF_TOPIC: "tf"}

    data = {"color": [], "depth": [], "info": [], "tf": []}
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        if topic in keys:
            data[keys[topic]].append(deserialize_message(raw, types[topic]))
    return data


def rate_report(stamps, name, problems):
    if len(stamps) < 2:
        problems.append(f"{name}: fewer than 2 messages")
        return ""
    # in recording order: sorting would turn a backward clock jump into a fake gap
    dt = np.diff(np.asarray(stamps, dtype=np.int64)) * 1e-9
    period = np.median(dt[dt > 0])
    fps = 1.0 / period
    back = np.where(dt < 0)[0]
    if len(back):
        problems.append(f"{name}: header stamp jumps backwards {len(back)}x "
                        f"(by {', '.join(f'{-dt[i]:.2f} s at frame {i + 1}' for i in back)})")
    gaps = np.where(dt > 2.5 * period)[0]
    if len(gaps):
        problems.append(f"{name}: {len(gaps)} gap(s) longer than 2.5 frames (largest {dt[gaps].max() * 1e3:.0f} ms)")
    return f"{fps:.1f} fps"


def check(path, out_dir):
    name = os.path.basename(os.path.normpath(path))
    problems, notes = [], []
    data = read_bag(path)

    # ---- colour -------------------------------------------------------------
    color_img, color_fail = None, 0
    for msg in (data["color"][len(data["color"]) // 2:] + data["color"][:len(data["color"]) // 2]):
        img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            color_img, color_msg = img, msg
            break
        color_fail += 1
    if color_img is None:
        problems.append("colour: no frame decodes")
        return name, problems, notes
    if color_fail:
        problems.append(f"colour: {color_fail} frame(s) failed to decode")
    ch, cw = color_img.shape[:2]
    color_frame = color_msg.header.frame_id
    notes.append(f"colour {cw}x{ch} '{color_frame}' {len(data['color'])} msgs "
                 f"{rate_report([stamp_ns(m) for m in data['color']], 'colour', problems)}")

    # ---- depth --------------------------------------------------------------
    if not data["depth"]:
        problems.append("depth: no messages")
        return name, problems, notes
    d0 = data["depth"][0]
    notes.append(f"depth  {d0.width}x{d0.height} '{d0.header.frame_id}' {d0.encoding} {len(data['depth'])} msgs "
                 f"{rate_report([stamp_ns(m) for m in data['depth']], 'depth', problems)}")
    if (d0.width, d0.height) != (cw, ch):
        problems.append(f"depth {d0.width}x{d0.height} != colour {cw}x{ch}: not registered to colour "
                        f"(or set color2depth_ratio = ({d0.width / cw:.4f}, {d0.height / ch:.4f}))")
    if d0.header.frame_id != color_frame:
        problems.append(f"depth frame '{d0.header.frame_id}' != colour frame '{color_frame}': not registered")
    if d0.encoding not in ("16UC1", "mono16"):
        problems.append(f"depth encoding {d0.encoding}: the annotators expect 16UC1 millimetres")

    idx = np.linspace(0, len(data["depth"]) - 1, min(DEPTH_SAMPLES, len(data["depth"]))).astype(int)
    valid, medians = [], []
    for i in idx:
        depth = decode_depth(data["depth"][i])
        if depth is None:
            continue
        ok = depth > 0
        valid.append(ok.mean())
        if ok.any():
            medians.append(np.median(depth[ok]))
    if valid:
        notes.append(f"depth  valid {np.median(valid) * 100:.0f}% (min {min(valid) * 100:.0f}%), "
                     f"median distance {np.median(medians):.2f} m")
        if np.median(valid) < MIN_VALID_DEPTH:
            problems.append(f"depth: only {np.median(valid) * 100:.0f}% valid pixels")

    # ---- sync ---------------------------------------------------------------
    cs = np.sort(np.array([stamp_ns(m) for m in data["color"]]))
    ds = np.array([stamp_ns(m) for m in data["depth"]])
    pos = np.clip(np.searchsorted(cs, ds), 1, len(cs) - 1)
    offset_ms = np.minimum(np.abs(cs[pos] - ds), np.abs(cs[pos - 1] - ds)) * 1e-6
    paired = int(np.sum(offset_ms <= PAIR_TOLERANCE_MS))
    notes.append(f"sync   {paired}/{len(ds)} depth frames within {PAIR_TOLERANCE_MS:.0f} ms of a colour frame, "
                 f"median offset {np.median(offset_ms):.1f} ms")
    if paired < 0.9 * len(ds):
        problems.append(f"sync: only {paired}/{len(ds)} depth frames have a colour frame within {PAIR_TOLERANCE_MS:.0f} ms")

    # ---- camera_info --------------------------------------------------------
    if not data["info"]:
        problems.append("camera_info: no messages")
    else:
        info = data["info"][0]
        k = np.array(info.k).reshape(3, 3)
        notes.append(f"info   {info.width}x{info.height} fx={k[0, 0]:.1f} fy={k[1, 1]:.1f} cx={k[0, 2]:.1f} cy={k[1, 2]:.1f}")
        if (info.width, info.height) != (cw, ch):
            problems.append(f"camera_info {info.width}x{info.height} != colour {cw}x{ch}")
        if k[0, 0] <= 0 or k[1, 1] <= 0:
            problems.append("camera_info: zero focal length")

    # ---- tf_static ----------------------------------------------------------
    frames = {(t.header.frame_id, t.child_frame_id) for m in data["tf"] for t in m.transforms}
    children = {c for _, c in frames}
    roots = {p for p, _ in frames} - children
    notes.append(f"tf     {len(frames)} static transforms, root(s): {', '.join(sorted(roots)) or '-'}")
    if color_frame not in children:
        problems.append(f"tf_static: '{color_frame}' is not in the tree (no camera pose)")

    # ---- preview ------------------------------------------------------------
    if out_dir:
        mid = data["depth"][len(data["depth"]) // 2]
        depth = decode_depth(mid)
        if depth is not None:
            vis = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255 / max(1.5, np.percentile(depth[depth > 0], 99) if (depth > 0).any() else 1.5)),
                                    cv2.COLORMAP_TURBO)
            vis[depth == 0] = 0
            vis = cv2.resize(vis, (cw, ch), interpolation=cv2.INTER_NEAREST)
            # colour with the depth edges drawn on top: misaligned edges mean misregistration
            edges = cv2.Canny(cv2.convertScaleAbs(depth, alpha=255 / 1.5), 30, 90)
            overlay = color_img.copy()
            overlay[cv2.resize(edges, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0] = (0, 255, 0)
            sheet = np.hstack([overlay, vis])
            scale = 1600 / sheet.shape[1]
            cv2.imwrite(os.path.join(out_dir, f"{name}.jpg"), cv2.resize(sheet, None, fx=scale, fy=scale))

    return name, problems, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="a bag folder, an .mcap file, or a folder of bag folders")
    parser.add_argument("--out", default="bag_check", help="folder for the preview images ('' to skip)")
    args = parser.parse_args()

    if glob.glob(os.path.join(args.path, "metadata.yaml")) or args.path.endswith(".mcap"):
        bags = [args.path]
    else:
        bags = sorted(d for d in glob.glob(os.path.join(args.path, "*")) if os.path.exists(os.path.join(d, "metadata.yaml")))
    if not bags:
        sys.exit(f"no bags found under {args.path}")
    if args.out:
        os.makedirs(args.out, exist_ok=True)

    failed = 0
    for bag in bags:
        try:
            name, problems, notes = check(bag, args.out)
        except Exception as e:   # a corrupt file should not stop the other bags
            name, problems, notes = os.path.basename(os.path.normpath(bag)), [f"could not read: {e}"], []
        failed += bool(problems)
        print(f"\n=== {name}: {'PROBLEMS' if problems else 'OK'}")
        for note in notes:
            print("    " + note)
        for problem in problems:
            print("  ! " + problem)

    print(f"\n{len(bags) - failed}/{len(bags)} bags OK" + (f", previews in {args.out}/" if args.out else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
