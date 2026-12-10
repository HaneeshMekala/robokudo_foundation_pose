"""A colour-and-size based object detector that feeds FoundationPose.

FoundationPose needs a segmentation mask per object before it can run
``register()``.  This annotator produces those masks for scenes where the
objects are strongly coloured and stand on a neutral surface: it thresholds the
colour image in HSV, splits the result into connected components, and then
identifies each component by measuring its *metric* size from the depth image
and matching that against the known CAD extents.

The size check is what makes the identification view independent - a bar seen
end-on looks compact in 2D but still measures 20 cm in 3D - and it doubles as a
rejection test, so blobs that are the right colour but the wrong size (a blue
sleeve, two objects merged by an occluding hand) are dropped instead of being
handed to the pose estimator as garbage.

Emits one ``ObjectHypothesis`` per accepted blob, carrying the ``ImageROI``
(rectangle plus cropped binary mask, in colour-image resolution) and a
``Classification`` whose ``class_id`` matches the ``mesh_obj_ids`` configured on
``FoundationPoseAnnotator``.  Place it before that annotator in the pipeline.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import py_trees

import robokudo.annotators.core as core
from robokudo.cas import CASViews
from robokudo.types.annotation import Classification
from robokudo.types.cv import ImageROI
from robokudo.types.scene import ObjectHypothesis

from typing_extensions import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# RoboKudo renamed this view ('CAM_INTRINSIC' -> 'CAMERA_INTRINSIC', same key and
# value); look it up so the code runs on both the older and the newer version.
CAM_INTRINSIC_VIEW = getattr(CASViews, "CAMERA_INTRINSIC", None) or getattr(CASViews, "CAM_INTRINSIC")


class ColorBlobDetector(core.BaseAnnotator):
    class Descriptor(core.BaseAnnotator.Descriptor):
        class Parameters:
            """Parameters of the :class:`ColorBlobDetector`.

            Attributes:
                hsv_ranges:              Named HSV bands that together select object pixels. Each entry maps a
                                         colour name to a list of (lower, upper) OpenCV-HSV triples; a colour
                                         needs more than one band when it wraps the hue circle, as red does.
                object_extents:          Maps an object id to the (x, y, z) extents of its CAD model in metres.
                                         Must use the same ids as 'FoundationPoseAnnotator.mesh_obj_ids'.
                object_names:            Maps an object id to the classname written into the 'Classification'.

                min_pixel_area:          Connected components smaller than this (in colour pixels) are ignored.
                morph_kernel_size:       Side length of the close/open kernel used to clean up the threshold.
                min_depth_pixels:        A blob needs at least this many valid depth pixels to be measurable.
                ignore_regions:          Rectangles (x0, y0, x1, y1) in colour pixels. A blob whose centre lies
                                         inside one is skipped - for fixed clutter in a fixed camera view that
                                         happens to have a part's colour and size.

                max_distance:            Blobs whose median depth exceeds this (metres) are dropped. Use it to
                                         cut away the background behind the working surface.
                depth_outlier_band:      Points further than this (metres) from the blob's median depth are
                                         discarded before measuring, which removes halo pixels at the silhouette.

                extent_match_tolerance:  Maximum mean error (metres) between the measured and the CAD extents
                                         for a blob to be accepted as that object.
                one_instance_per_class:  If 'True', keep only the best matching blob per object id. Use it when
                                         the scene contains at most one instance of each model; it removes the
                                         duplicate detections that occlusions tend to produce.
                object_max_instances:    Maps an object id to the number of blobs it may claim, overriding
                                         'one_instance_per_class' for that id (e.g. 2 for a pair of identical
                                         wheels).

                object_colors:           Maps an object id to a key of 'hsv_ranges'. If empty, all bands are
                                         merged into one mask and every blob is compared with every object. If
                                         set, every object needs an entry: each colour is segmented on its own,
                                         so touching parts of different colours stay apart, and a blob is only
                                         compared with the objects of its colour.
                assign_one_to_one:       If 'False', a blob is only ever labelled with its best matching object.
                                         If 'True', it may fall back to its next best object (still within
                                         'extent_match_tolerance') when the best one is already taken by a
                                         closer match. Use it for parts that look alike, e.g. two wings of the
                                         same colour and size, so both get a label instead of one being dropped.
                object_heights:          Maps an object id to how far its visible surface rises (metres) when it
                                         lies on the table: the smallest of the three measured extents. That
                                         value is normally ignored, because for most parts it is not their true
                                         thickness (a wheel lying flat shows almost none). For the objects listed
                                         here, the difference to it is added to the match error, so it only
                                         decides between look-alikes: it changes which object a blob gets, never
                                         whether it matches at all ('extent_match_tolerance' still looks at the
                                         two largest extents only). E.g. propeller (flat, ~0.016) and chassis
                                         (fork standing up, ~0.030) have the same footprint.

                clear_own_hypotheses:    If 'True', drop the 'ObjectHypothesis' this annotator wrote in earlier
                                         iterations before writing new ones. The CAS is not emptied between
                                         pipeline runs, so without this the hypotheses pile up. Set it to
                                         'False' only when something downstream (e.g. an 'ObjectAssociator')
                                         takes over the lifetime of the hypotheses.

                draw_visualization:      If 'True', publish an overlay image to the annotator output.
            """

            def __init__(self):
                self.hsv_ranges: Dict[str, List[Tuple[Sequence[int], Sequence[int]]]] = {
                    # red wraps around hue 0, so it needs a band at each end
                    "red": [((0, 110, 60), (10, 255, 255)),
                            ((170, 110, 60), (180, 255, 255))],
                    "blue": [((95, 110, 60), (130, 255, 255))],
                }
                self.object_extents: Dict[int, Sequence[float]] = {}
                self.object_names: Dict[int, str] = {}

                self.min_pixel_area: int = 1500
                self.morph_kernel_size: int = 7
                self.min_depth_pixels: int = 200
                self.ignore_regions: List[Tuple[int, int, int, int]] = []

                self.max_distance: float = 1.2
                self.depth_outlier_band: float = 0.15

                self.extent_match_tolerance: float = 0.05
                self.one_instance_per_class: bool = True
                self.object_max_instances: Dict[int, int] = {}

                self.object_colors: Dict[int, str] = {}
                self.assign_one_to_one: bool = False
                self.object_heights: Dict[int, float] = {}

                self.clear_own_hypotheses: bool = True

                self.draw_visualization: bool = True
        parameters = Parameters()

    def __init__(self, name: str = "ColorBlobDetector", descriptor: Descriptor = Descriptor()):
        super().__init__(name, descriptor)

        # object id -> CAD extents sorted large to small, prepared once
        self.sorted_extents: Dict[int, np.ndarray] = {}

    def setup(self, timeout: float = None, node=None, visitor=None) -> bool:
        """Validate the configuration and pre-sort the CAD extents."""
        logger.debug("{}.setup()".format(self.__class__.__name__))

        params = self.descriptor.parameters

        assert params.object_extents, "'object_extents' is empty - nothing could ever be identified."

        for obj_id, extents in params.object_extents.items():
            extents = np.asarray(extents, dtype=np.float64)
            assert extents.shape == (3,), f"Extents of object {obj_id} must have 3 elements."
            assert np.all(extents > 0), f"Extents of object {obj_id} must be positive."
            # sorting makes the comparison independent of how the mesh happens to be axis-aligned
            self.sorted_extents[obj_id] = np.sort(extents)[::-1]

        if params.object_colors:
            missing = set(params.object_extents) - set(params.object_colors)
            assert not missing, f"'object_colors' has no colour for object(s) {sorted(missing)}."
            unknown = set(params.object_colors.values()) - set(params.hsv_ranges)
            assert not unknown, f"'object_colors' uses colour(s) {sorted(unknown)} that 'hsv_ranges' does not define."

        unknown_ids = set(params.object_heights) - set(params.object_extents)
        assert not unknown_ids, f"'object_heights' has object id(s) {sorted(unknown_ids)} without 'object_extents'."

        return True

    def colour_groups(self) -> Dict[Optional[str], Tuple[List[str], List[int]]]:
        """Split the objects into the groups that are segmented together.

        :return: Group name -> (the 'hsv_ranges' keys to threshold, the object ids to match against)
        """
        params = self.descriptor.parameters

        if not params.object_colors:
            return {None: (list(params.hsv_ranges), list(self.sorted_extents))}

        groups: Dict[Optional[str], Tuple[List[str], List[int]]] = {}
        for obj_id in self.sorted_extents:
            colour = params.object_colors[obj_id]
            groups.setdefault(colour, ([colour], []))[1].append(obj_id)
        return groups

    def segment(self, color_image: np.ndarray, colours: Optional[Sequence[str]] = None) -> np.ndarray:
        """Label the object pixels of a BGR image.

        :param np.ndarray color_image: H x W x 3 (BGR)
        :param colours: Keys of 'hsv_ranges' to threshold; all of them if 'None'
        :return: H x W int32 label image, 0 is background
        :rtype: np.ndarray
        """
        params = self.descriptor.parameters
        if colours is None:
            colours = list(params.hsv_ranges)

        hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)   # H x W x 3

        selected = np.zeros(hsv.shape[:2], dtype=np.uint8)   # H x W
        for colour in colours:
            for lower, upper in params.hsv_ranges[colour]:
                selected |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))

        # close first to bridge the specular highlights that split a face in two,
        # then open to drop the speckle the threshold picks up elsewhere
        kernel = np.ones((params.morph_kernel_size, params.morph_kernel_size), np.uint8)
        selected = cv2.morphologyEx(selected, cv2.MORPH_CLOSE, kernel)
        selected = cv2.morphologyEx(selected, cv2.MORPH_OPEN, kernel)

        _, labels = cv2.connectedComponents(selected, connectivity=8)

        return labels   # H x W

    def measure(self, mask_depth: np.ndarray, depth: np.ndarray, cam_intrinsics: np.ndarray) \
            -> Optional[Tuple[np.ndarray, float]]:
        """Measure the metric extents of the surface patch a mask covers.

        Back-projects the masked depth pixels into camera space and takes the spread
        along the principal axes of that point set. Only the object's visible side is
        measured, so the smallest of the three numbers is unreliable - the caller
        compares the two largest.

        :param np.ndarray mask_depth: H' x W' bool mask in depth resolution
        :param np.ndarray depth: H' x W' depth in metres
        :param np.ndarray cam_intrinsics: 3 x 3 intrinsics matching the depth resolution
        :return: Extents (3, sorted large to small) and the median distance, or 'None'
        :rtype: Optional[Tuple[np.ndarray, float]]
        """
        params = self.descriptor.parameters

        rows, cols = np.nonzero(mask_depth & (depth > 0.0))
        if len(cols) < params.min_depth_pixels:
            return None

        # back-project the pixels to camera space: p = z * K^-1 * (u, v, 1)
        z = depth[rows, cols].astype(np.float64)                        # N
        pixels = np.vstack([cols, rows, np.ones_like(cols)])            # 3 x N
        points = (np.linalg.inv(cam_intrinsics) @ pixels * z).T         # N x 3

        # the silhouette of a depth image carries a halo of interpolated pixels that
        # sit between the object and the background - cut them before measuring
        points = points[np.abs(points[:, 2] - np.median(points[:, 2])) < params.depth_outlier_band]
        if len(points) < params.min_depth_pixels:
            return None

        distance = float(np.median(points[:, 2]))
        if distance > params.max_distance:
            return None

        # principal axes of the patch, so the measurement does not depend on how the
        # object happens to be rotated with respect to the camera
        centered = points - points.mean(axis=0)                         # N x 3
        _, _, basis = np.linalg.svd(centered, full_matrices=False)      # 3 x 3
        projected = centered @ basis.T                                  # N x 3
        extents = projected.max(axis=0) - projected.min(axis=0)         # 3

        return np.sort(extents)[::-1], distance

    def identify(self, extents: np.ndarray, obj_ids: Optional[Sequence[int]] = None) -> List[Tuple[int, float]]:
        """Match measured extents against the CAD models.

        :param np.ndarray extents: 3 measured extents, sorted large to small
        :param obj_ids: Objects to compare with; all of them if 'None'
        :return: (object id, match error in metres) for every object within the tolerance, best first.
                 For objects in 'object_heights' the error includes the height difference.
                 Only the best one unless 'assign_one_to_one' is set; empty if nothing fits.
        :rtype: List[Tuple[int, float]]
        """
        params = self.descriptor.parameters
        if obj_ids is None:
            obj_ids = list(self.sorted_extents)

        matches = []
        for obj_id in obj_ids:
            # only the two largest are compared: the third axis points away from the
            # camera and is truncated by self-occlusion
            error = float(np.abs(extents[:2] - self.sorted_extents[obj_id][:2]).mean())
            if error > params.extent_match_tolerance:
                continue
            if obj_id in params.object_heights:
                # tie-breaker between look-alikes, see 'object_heights'
                error += abs(float(extents[2]) - params.object_heights[obj_id])
            matches.append((obj_id, error))

        matches.sort(key=lambda match: match[1])

        return matches if params.assign_one_to_one else matches[:1]

    def in_ignored_region(self, mask_color: np.ndarray) -> bool:
        """Whether the centre of a blob lies inside one of 'ignore_regions'."""
        rows, cols = np.nonzero(mask_color)
        cx, cy = float(cols.mean()), float(rows.mean())
        return any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in self.descriptor.parameters.ignore_regions)

    def max_instances(self, obj_id: int) -> float:
        """How many blobs an object may claim."""
        params = self.descriptor.parameters
        if obj_id in params.object_max_instances:
            return params.object_max_instances[obj_id]
        return 1 if params.one_instance_per_class else np.inf

    def make_hypothesis(self, mask_color: np.ndarray, obj_id: int, confidence: float,
                        instance: int = 0) -> ObjectHypothesis:
        """Wrap a colour-resolution mask into an 'ObjectHypothesis'.

        :param np.ndarray mask_color: H x W bool mask in colour resolution
        :param int obj_id: Identified object id
        :param float confidence: Match confidence in (0, 1]
        :param int instance: Index among the blobs labelled with this object, to keep the ids unique
        :rtype: ObjectHypothesis
        """
        rows, cols = np.nonzero(mask_color)
        x, y = int(cols.min()), int(rows.min())
        w, h = int(cols.max() - x + 1), int(rows.max() - y + 1)

        roi = ImageROI()
        roi.roi.pos.x = x
        roi.roi.pos.y = y
        roi.roi.width = w
        roi.roi.height = h
        # FoundationPose expects the mask cropped to the rectangle, not the full image
        roi.mask = mask_color[y: y + h, x: x + w].astype(np.uint8)

        classification = Classification()
        classification.source = self.name
        classification.classname = self.descriptor.parameters.object_names.get(obj_id, str(obj_id))
        classification.class_id = obj_id
        classification.confidence = confidence

        hypothesis = ObjectHypothesis()
        hypothesis.source = self.name
        hypothesis.id = str(obj_id) if instance == 0 else f"{obj_id}_{instance}"
        hypothesis.roi = roi
        hypothesis.annotations = [classification]

        return hypothesis

    def update(self) -> py_trees.common.Status:
        cas = self.get_cas()
        params = self.descriptor.parameters

        color_image = cas.get_copy(CASViews.COLOR_IMAGE)                        # H x W x 3 (BGR)
        depth = cas.get(CASViews.DEPTH_IMAGE).astype(np.float32) * 1e-3         # H' x W' (in meter)
        color2depth_ratio = cas.get(CASViews.COLOR2DEPTH_RATIO)                 # (sx, sy)

        # the intrinsics describe the colour camera, so scale them to the depth
        # resolution before back-projecting depth pixels - same as FoundationPoseAnnotator
        cam_intrinsics = np.array(cas.get(CAM_INTRINSIC_VIEW).intrinsic_matrix)  # 3 x 3
        cam_intrinsics_scaled = cam_intrinsics.copy()
        cam_intrinsics_scaled[0, :3] *= color2depth_ratio[0]
        cam_intrinsics_scaled[1, :3] *= color2depth_ratio[1]

        depth_height, depth_width = depth.shape[:2]

        # every (match error, blob, object) pair that survives the size check
        candidates: List[Tuple[float, int, int]] = []
        blob_masks: List[np.ndarray] = []

        for colours, obj_ids in self.colour_groups().values():
            labels = self.segment(color_image, colours)                         # H x W

            for label in range(1, int(labels.max()) + 1):
                mask_color = labels == label                                    # H x W
                if int(mask_color.sum()) < params.min_pixel_area:
                    continue
                if params.ignore_regions and self.in_ignored_region(mask_color):
                    continue

                # bring the mask into depth resolution to sample the depth image
                mask_depth = cv2.resize(mask_color.astype(np.uint8), (depth_width, depth_height),
                                        interpolation=cv2.INTER_NEAREST).astype(bool)   # H' x W'

                measured = self.measure(mask_depth, depth, cam_intrinsics_scaled)
                if measured is None:
                    continue

                matches = self.identify(measured[0], obj_ids)
                if not matches:
                    continue

                blob_index = len(blob_masks)
                blob_masks.append(mask_color)
                candidates.extend((error, blob_index, obj_id) for obj_id, error in matches)

        # hand out the labels greedily, closest match first: each blob gets at most one
        # label and each object at most 'max_instances' blobs
        claimed: Dict[int, int] = {}
        used_blobs = set()
        object_hypotheses = []
        for error, blob_index, obj_id in sorted(candidates, key=lambda candidate: candidate[0]):
            if blob_index in used_blobs or claimed.get(obj_id, 0) >= self.max_instances(obj_id):
                continue
            used_blobs.add(blob_index)
            instance = claimed.get(obj_id, 0)
            claimed[obj_id] = instance + 1

            # a perfect match scores 1.0, a match at the tolerance scores ~0.0
            confidence = float(np.clip(1.0 - error / params.extent_match_tolerance, 1e-3, 1.0))
            object_hypotheses.append(self.make_hypothesis(blob_masks[blob_index], obj_id, confidence, instance))

        if params.clear_own_hypotheses:
            # the CAS keeps its annotations across pipeline iterations, so remove the
            # ones this annotator contributed last time before adding the new ones
            cas.annotations = [annotation for annotation in cas.annotations
                               if not (isinstance(annotation, ObjectHypothesis)
                                       and annotation.source == self.name)]

        cas.annotations.extend(object_hypotheses)

        if params.draw_visualization:
            self.get_annotator_output_struct().set_image(
                self.draw(color_image, object_hypotheses))

        logger.debug(f"{self.name}: {len(object_hypotheses)} hypothesis")

        return py_trees.common.Status.SUCCESS

    @staticmethod
    def draw(color_image: np.ndarray, hypotheses: List[ObjectHypothesis]) -> np.ndarray:
        """Tint each detected mask and label it with its class and confidence."""
        vis = color_image.copy()

        for hypothesis in hypotheses:
            classification = hypothesis.annotations[0]
            rect = hypothesis.roi.roi
            x, y, w, h = rect.pos.x, rect.pos.y, rect.width, rect.height

            crop = vis[y: y + h, x: x + w]
            selected = hypothesis.roi.mask.astype(bool)
            crop[selected] = (0.45 * np.array((0, 255, 255)) + 0.55 * crop[selected]).astype(np.uint8)

            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 255, 255), 2)
            cv2.putText(vis, f"{classification.classname} {classification.confidence:.2f}",
                        (x, max(0, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        return vis
