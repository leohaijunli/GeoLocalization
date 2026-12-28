"""Frame-local route to shoreline verification before PnP candidate truncation."""
import numpy as np
from trailfix.core.scene_gate import low_texture_fraction
from . import ltc_landmark_vision as lm
from .ltc_shore_update import ShoreUpdate


class ShoreRoute(ShoreUpdate):
    def eligible(self, gray):
        # Reuse the legacy threshold without taking a whole-flight median.
        if low_texture_fraction(gray) < .35:
            return False
        mask = lm.query_mask(gray)
        if not mask.any() or mask.all():
            return False
        if self.features is None:
            self.features = lm.map_features(self.ortho, self.affine)
        return self.features["distance"] is not None

    def search(self, row, gray, refs, matcher, bounds):
        if not self.eligible(gray):
            return None
        if not hasattr(self, "height"):
            self.height = float(np.median(self.surface.z[self.surface.valid]))
        _, ranked, counts = lm.frame_candidates(gray, refs, matcher, self.surface,
                                                self.camera, bounds, self.features, self.height)
        chosen, status, restored = lm.select(ranked)
        if chosen is None or chosen["landmark"]["iou"] <= 0:
            return None
        # One observation, with scalar quality as in the landmark solver.
        pose = lm.clean_pose(chosen["pose"])
        return dict(frame=row["frame"], timestamp_us=row["timestamp_us"],
                    cov_forest=row["forest_fraction"], status=status, camera_pose=pose,
                    candidates=[], search_mode="shore_global", pairs_evaluated=counts["pairs_considered"],
                    query_extractions=len(lm.vision.ROTATIONS), boundary=dict(
                        reason="landmark", recovered=restored, count=len(ranked),
                        score=chosen["landmark"], window=chosen["window"], turns=chosen["turns"]))
