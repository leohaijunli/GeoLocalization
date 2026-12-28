"""Compare a live rc2 run or certify that its added routing gate never fires."""
import csv
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from experiments.report_real import out, save, summarize, stage13
from lab.ltc.io_utils import fingerprint
from trailfix.core.scene_gate import low_texture_fraction


def compare(cache):
    legacy = stage13(cache)
    reports, frames = [], []
    cv2.setNumThreads(1)
    for path in sorted((out / "shore/dsm-1.5").glob("*.json")):
        base = json.loads(path.read_bytes())
        case = base["case"]
        old = legacy["forest01" if case == "forest-repeat" else case]
        folder = cache / case
        assert fingerprint(folder/"inputs.json") == base["inputs"]["inputs.json"]
        meta = json.loads((folder/"inputs.json").read_bytes())["camera"]["frames"]
        fractions = []
        for j, frame in zip(base["jobs"], meta[:len(base["jobs"])], strict=True):
            assert j["visual"]["timestamp_us"] == frame["timestamp_us"]
            image = folder / f"{frame['frame']}.png"
            assert fingerprint(image) == frame["sha256"]
            gray = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), 0)
            fractions.append(low_texture_fraction(gray))
        live = out / "shore_route/dsm-1.5" / path.name
        if live.exists():
            r = json.loads(live.read_bytes())
            assert r["config"]["structure"]["revision"] == "1.1-rc2"
            for k in ("inputs", "reference_hash", "delay_s", "models", "provider"):
                assert r[k] == base[k]
            source = "rc2_live"
        else:
            if any(x >= .35 for x in fractions):
                raise RuntimeError(f"Run shore_route on {case} before comparing")
            r, source = base, "rc1_reused_gate_closed"
        selected = 0
        for f,j,b,e in zip(fractions,r["jobs"],base["errors_m"],r["errors_m"],strict=True):
            v = j["visual"]
            route = v.get("search_mode") == "shore_global"
            selected += int(route)
            frames.append(dict(case=case,source=source,frame=v["frame"],time_s=j["capture"],
                               low_texture=f,landmark=route,fix=j["result"],rc1_m=b,rc2_m=e))
        reports.append(dict(**summarize(case,r["errors_m"]),source=source,landmarks=selected,
                            rc1_rmse_m=(base["metrics"] or {}).get("rmse_m"),
                            stage13_rmse_m=old.get("rmse_m"),stage13_within10=old["within10"]))
    if not reports:
        raise ValueError("Missing rc1 observations")
    save("rc2_comparison.csv",reports)
    save("rc2_frames.csv",frames)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
