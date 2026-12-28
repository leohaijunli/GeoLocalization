"""Causal shoreline evidence for competing visual hypotheses."""
from types import SimpleNamespace
import numpy as np
from . import ltc_landmark_vision as lm
from .ltc_shore_update import ShoreUpdate


class ShoreRank(ShoreUpdate):
    def rank(self, gray, row):
        candidates = row.get("candidates") or []
        if len(candidates) < 2:
            return row
        audit = dict(reason="no_evidence")
        result = dict(row, shoreline_rank=audit)
        try:
            mask = lm.query_mask(gray)
            # Stage 13's low-texture threshold, applied to connected regions
            # of this frame alone. A uniform image supplies no boundary.
            if mask.mean() < .35 or mask.all():
                return result
            if self.features is None:
                self.features = lm.map_features(self.ortho, self.affine)
            if self.features["distance"] is None:
                return result
            if not hasattr(self, "height"):
                self.height = float(np.median(self.surface.z[self.surface.valid]))
            scores = []
            for c in candidates:
                pose = SimpleNamespace(easting_northing_height=np.asarray(c["enu_m"]),
                                       r_world_camera=np.asarray(c["r_world_camera"]))
                scores.append(lm.landmark_score(pose, mask, self.features, self.camera,
                                                self.surface, self.height))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, lm.cv2.error):
            audit["reason"] = "invalid_geometry"
            return result
        audit["scores"] = scores
        eligible = [i for i,s in enumerate(scores) if lm.landmark_ok(s) and s["iou"] > 0]
        if not eligible:
            return result
        # Keep ambiguous candidates when edge and area disagree.
        winner = max(eligible, key=lambda i: scores[i]["agreement"])
        for i in eligible:
            if i != winner and (scores[i]["agreement"] >= scores[winner]["agreement"]
                               or scores[i]["shore_median_m"] <= scores[winner]["shore_median_m"]):
                audit["reason"] = "conflict"
                return result
        chosen = candidates[winner]
        audit.update(reason="selected", index=winner, original_count=len(candidates))
        result.update(camera_pose=chosen, candidates=[chosen],
                      status="visual_fix" if chosen["geometry_ok"] else "partial_geometry_fix")
        return result
