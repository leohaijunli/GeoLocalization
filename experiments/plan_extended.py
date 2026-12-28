"""Plan time-contiguous LTC extensions from released 50 Hz metadata, without INS."""
from pathlib import Path
import csv,json,sys,math
from collections import defaultdict
import numpy as np
from lab.ltc.ltc_forest_cases import CASES, TERRAINS
from lab.ltc.ltc_forest_inputs import PIXELS
from lab.ltc.io_utils import fingerprint

ROOT=Path(__file__).resolve().parents[1]
STARTS=[
 ('forest_winter','forest_long_31s','forest'),('forest_summer','forest_summer_11s','forest'),
 ('suburb_autumn','suburb_long_31s','suburb'),('suburb_winter','suburb_winter_11s','suburb'),
 ('suburb_summer','suburb_summer_11s','suburb'),('water_winter','water_long_31s','water'),
 ('urban_winter','urban01','urban'),('forest_june14','forest02','forest')]
SEEDS={'forest_summer_11s':5,'suburb_winter_11s':13,'suburb_summer_11s':12}

def read_rows(file,key,needed):
    result={}
    with file.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.reader(f)
        fields=next(reader)
        k=fields.index(key)
        for values in reader:
            idx=int(values[k])
            if idx in needed:
                if idx in result:
                    raise ValueError(f"Duplicate index {idx} in {file}")
                result[idx]=dict(zip(fields,values))
    return result


def inspect(cache):
    groups=defaultdict(list)
    for name,src,terrain in STARTS:
        manifest=json.loads((cache/src/"inputs.json").read_bytes())
        first=manifest["camera"]["frames"][0]["frame"]
        chunk=SEEDS[src] if src in SEEDS else CASES[src].chunk
        groups[manifest["campaign"]].append((name,first,chunk,terrain))
    plans=[]
    for campaign,items in groups.items():
        d=cache/campaign
        needed=set(i for _,a,_,_ in items for i in range(a,a+6001))
        ts=read_rows(d/"camera.csv","index",needed)
        boxes=read_rows(d/"image_bounding_boxes.csv","image_index",needed)
        semantic=read_rows(d/"semantic_coverage.csv","image_index",needed)
        digests={f:fingerprint(d/f) for f in ["camera.csv","semantic_coverage.csv","image_bounding_boxes.csv"]}
        for name,a,chunk,terrain in items:
            for seconds in ((60,63,90,120) if name=="suburb_winter" else (60,90,120)):
                b=a+50*seconds
                ids=range(a,b+1)
                if not all(i in ts and i in boxes and i in semantic for i in ids):
                    print(name,seconds,"missing metadata",flush=True)
                    continue
                t=np.array([int(ts[i]["timestamp"]) for i in ids])
                if not (np.all(np.abs(np.diff(t)-20000)<=1000) and np.all(np.abs(np.diff(t[::50])-1000000)<=1000)):
                    print(name,seconds,"timestamp gap",flush=True)
                    continue
                x,y=[np.array([float(boxes[i][c+"_utm_"+axis]) for i in ids for c in ["ul","ur","ll","lr"]]) for axis in "xy"]
                bounds=[math.floor(v/100)*100-100 for v in (x.min(),y.min())]+[math.ceil(v/100)*100+100 for v in (x.max(),y.max())]
                shares={k:np.array([sum(int(semantic[i][c]) for c in v.codes)/PIXELS for i in ids]) for k,v in TERRAINS.items()}
                pure=shares[terrain]>=TERRAINS[terrain].minimum
                if terrain=="suburb":
                    pure &= shares["urban"]<=TERRAINS[terrain].continuous_urban_limit
                rec=dict(name=("suburb_to_urban_63s" if seconds==63 else f"{name}_{seconds}s"),campaign=campaign,first=a,last=b,chunk_hint=chunk,
                         seconds=seconds,raw_frames=len(t),query_frames=seconds+1,span_us=int(t[-1]-t[0]),
                         start_scene=terrain,scene_fraction=round(float(pure.mean()),5),
                         mean_coverage={k:round(float(v.mean()),5) for k,v in shares.items()},
                         bounds=bounds,metadata=digests)
                plans.append(rec)
                print(rec['name'],bounds,rec['scene_fraction'],flush=True)
    return plans


if __name__=="__main__":
    plans=inspect(Path(sys.argv[1]))
    dest=ROOT/'configs/ltc/extended.json'
    dest.write_text(json.dumps(plans,indent=2)+'\n',encoding='utf8')

