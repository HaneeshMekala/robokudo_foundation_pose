import logging

# The annotators log through module loggers ('robokudo_foundation_pose.annotator.*').
# RoboKudo's 'logging_levels.yaml' only sets levels for its own loggers, so ours would
# fall back to Python's default (WARNING) and their INFO lines, e.g. SamMaskRefiner's
# timing, would disappear.  FoundationPose's internals (estimater, learning.*) stay at
# the default, which keeps their per-batch messages out of the console.
logging.getLogger(__name__).setLevel(logging.INFO)
