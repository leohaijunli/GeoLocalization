"""Prepare 13-second LTC clips using the original metadata, image and INS readers."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import requests

from lab.ltc.ltc_forest_cases import CASES, FOREST_LONG, SUBURB_LONG
from lab.ltc.ltc_forest_inputs import stage, Ranges, csv_window
from lab.ltc.ltc_forest_map import build
from lab.ltc.ltc_forest_score import parse_reference

ROOT = Path(__file__).resolve().parents[1]
CROSS = [
    (FOREST_LONG,"forest_winter_13s",FOREST_LONG.campaign,109500,6),
    (FOREST_LONG,"forest_summer_13s","2022-06-10-10-42-22",167600,5),
    (SUBURB_LONG,"suburb_summer_13s","2022-06-14-10-16-48",215700,12),
    (SUBURB_LONG,"suburb_autumn_13s",SUBURB_LONG.campaign,176400,13),
    (SUBURB_LONG,"suburb_winter_13s","2024-01-29-12-31-01",163900,13),
]
registry = {name: CASES[name] for name in json.loads((ROOT/"configs/ltc/short13.json").read_bytes())}
registry.update({name: replace(base,name=name,campaign=campaign,first=start,last=start+650,chunk=chunk)
                 for base,name,campaign,start,chunk in CROSS})


def prepare(root,case):
    folder = root/"cache"/case.name
    manifest = folder/"inputs.json"
    if not manifest.exists():
        stage(root/"metadata"/case.campaign,folder,True,case)
    data = json.loads(manifest.read_bytes())
    frames = data["camera"]["frames"]
    case.validate_timeline(frames)
    if data["campaign"] != case.campaign or tuple(data["map_bounds"]) != case.bounds:
        raise ValueError("Wrong campaign or map")
    stamps = np.array([r["timestamp_us"] for r in frames])
    ins = root/"assets"/f"ins-slice-{case.name}.csv"
    ins.parent.mkdir(exist_ok=True,parents=True)
    if not ins.exists():
        with requests.Session() as session:
            text = csv_window(Ranges(case.base+"ins.csv",session),int(stamps[0]),int(stamps[-1]))
        parse_reference(text,stamps)
        with ins.open("x",encoding="ascii",newline="") as f:
            f.write(text)
    parse_reference(ins.read_text("ascii"),stamps)
    if not (folder/"map.json").exists():
        build(root/"tiles",folder,True,case)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--case",action="append",choices=list(registry))
    args=parser.parse_args()
    for name in args.case or registry:
        c=registry[name]
        print(name,c.campaign,c.first,c.last,len(c.frame_ids),flush=True)
        if args.fetch:
            prepare(args.root,c)
