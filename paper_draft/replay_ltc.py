"""Offline LTC study. Use the frozen system and change one switch at a time."""
from copy import deepcopy
import json
import os
from pathlib import Path
from unittest.mock import patch

from experiments.rc73 import Adaptive, QueryCache, ROOT, g
from experiments import check_rc8, rc7_tiles

CACHE = Path(os.environ.get("LTC_CACHE", Path.home() / "AppData/Local/Temp/opencode/trailfix-ltc"))
OUT = ROOT / "paper_ltc"
SITES = ("water_long_31s", "forest_long_31s", "suburb_long_31s")
REVISITS = ("suburb_winter_11s", "suburb_summer_11s", "forest_summer_11s")
VARIANTS = ("no_shift", "no_joint", "no_information", "no_heading_priority")


def read(path):
    return json.loads(path.read_bytes())


def evaluate(case, variant, spec):
    base = read(ROOT / "rc73_fast" / ((case.split("_")[0] + "_long_31s") + ".json"))
    file = OUT / variant / (case + ".json")
    file.parent.mkdir(exist_ok=True, parents=True)
    print("Evaluating", case, variant, flush=True)
    expected = deepcopy(spec["config"])
    if variant == "no_information":
        expected["fusion"]["use_info_matrix"] = False
    if variant == "no_joint":
        expected["vision"]["merge_tile_correspondences"] = False
    if variant == "no_shift":
        expected["map_view"]["extra_pairs"] = 0
    if variant == "no_heading_priority":
        expected["map_view"]["heading_first"] = False

    if not file.exists():
        pairs = QueryCache(g.RaCoAlikedLightGlueMatcher(CACHE, 1, device="cpu"), ROOT / "pairs" / case)
        policy = Adaptive(pairs, "fast")
        if variant == "no_shift":
            policy.select = lambda *args: None
            policy.settings["extra_pairs"] = 0
        if variant == "no_heading_priority":
            original = policy.row
            def all_headings(*args, **kw):
                kw["prior_heading_fallback_only"] = False
                return original(*args, **kw)
            policy.row = all_headings
            policy.settings["heading_first"] = False
        config = rc7_tiles.config()
        config["vision"] = deepcopy(expected["vision"])
        config["fusion"] = deepcopy(expected["fusion"])
        with patch.object(rc7_tiles, "config", return_value=config):
            result = policy.evaluate(CACHE, case, "rc73_fast")
        result["study_arm"] = variant
    else:
        result = read(file)
    assert result["study_arm"] == variant and result["case"] == case
    assert result["config"] == expected and result["delay_s"] == 0
    for key in ["models", "provider", "runtime"]:
        assert result[key] == base[key]
    for name, digest in result["inputs"].items():
        assert g.fingerprint(CACHE / case / name) == digest
    assert g.fingerprint(CACHE / "long_assets" / ("ins-slice-" + case + ".csv")) == result["reference_hash"]
    if case in SITES:
        assert result["inputs"] == base["inputs"] and result["reference_hash"] == base["reference_hash"]
    for key in ("ortho", "dsm"):
        assert read(CACHE / case / "map.json")[key]["sha256"] == read(CACHE / base["case"] / "map.json")[key]["sha256"]
    if variant == "no_shift":
        assert not any("crop_px" in j["visual"]["extra_view"] for j in result["jobs"])
    if variant == "no_joint":
        assert not any(a["called"] for j in result["jobs"] for a in j["visual"]["merge_audit"])
    if not file.exists():
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
        tmp.replace(file)
    print("Verified", case, variant, result["metrics"], result["availability"], result["success10"], flush=True)


if __name__ == "__main__":
    check_rc8.verify()
    spec = read(Path("configs/rc8_navigation.json"))
    for case in REVISITS:
        evaluate(case, "proposed", spec)
    for variant in VARIANTS:
        for case in SITES:
            evaluate(case, variant, spec)
