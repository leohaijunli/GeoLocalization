"""Audit continuous flight queries and stage missing images across LTC ZIP volumes."""
import csv,json,sys,shutil
from pathlib import Path
from zipfile import ZipFile
import requests
from lab.ltc.ltc_forest_inputs import Ranges,ZipRanges,camera_images
from lab.ltc.ltc_forest_cases import ForestCase
from lab.ltc.io_utils import fingerprint
from experiments.plan_extended import ROOT,read_rows

def stage(plan,rows,out):
    folder=out/plan["name"]
    folder.mkdir(parents=True,exist_ok=True)
    missing={}
    for r in rows:
        dest=folder/f"{r['frame']}.png"
        if r["source"]:
            if not dest.exists():
                shutil.copyfile(r["source"],dest)
            if fingerprint(dest)!=r["sha256"]:
                raise ValueError(dest)
        else:
            missing[r["frame"]]=r
    campaign=plan["campaign"]
    for chunk in range(plan["chunk_hint"],plan["chunk_hint"]+3):
        if not missing:
            break
        case=ForestCase(plan["name"],campaign,plan["first"],plan["last"],chunk,tuple(plan["bounds"]),())
        url=case.base+f"images/{campaign}_images_{chunk:05d}.zip"
        with requests.Session() as session,ZipFile(ZipRanges(Ranges(url,session))) as archive:
            names=set(archive.namelist())
        part=[r for i,r in missing.items() if f"{campaign}_images/{i}.png" in names]
        if part:
            info=camera_images(part,folder,case)
            for f in info["frames"]:
                missing.pop(f["frame"]).update(sha256=f["sha256"],source=url)
    if missing:
        raise ValueError(f"Unresolved frames: {list(missing)}")
    (folder/"images_only.json").write_text(json.dumps(rows,indent=2))

def audit(cache,out,fetch=None):
    out.mkdir(parents=True,exist_ok=True)
    known={}
    for file in cache.glob("*/inputs.json"):
        d=json.loads(file.read_bytes())
        for f in d["camera"]["frames"]:
            p=file.parent/f"{f['frame']}.png"
            if not p.exists(): continue
            k=(d["campaign"],f["frame"])
            if fingerprint(p)!=f["sha256"] or (k in known and known[k][:2]!=(f["timestamp_us"],f["sha256"])):
                raise ValueError(f"Conflicting image {p}")
            known[k]=(f["timestamp_us"],f["sha256"],str(p))
    plans=json.loads((ROOT/"configs/ltc/extended.json").read_bytes())
    table=[]
    for campaign in sorted(set(p["campaign"] for p in plans)):
        group=[p for p in plans if p["campaign"]==campaign]
        ids=set(i for p in group for i in range(p["first"],p["last"]+1,50))
        file=cache/campaign/"camera.csv"
        if fingerprint(file)!=group[0]["metadata"]["camera.csv"]:
            raise ValueError(file)
        ts=read_rows(file,"index",ids)
        for p in group:
            rows=[]
            for i in range(p["first"],p["last"]+1,50):
                stamp=int(ts[i]["timestamp"])
                t,h,path=known.get((campaign,i),(stamp,"",""))
                if stamp!=t: raise ValueError(i)
                rows.append(dict(frame=i,timestamp_us=t,source=path,sha256=h))
            available=sum(bool(r["source"]) for r in rows)
            table.append([p["name"],campaign,p["first"],p["last"],len(rows),available,len(rows)-available])
            if fetch==p["name"]:stage(p,rows,out)
            with (out/(p["name"]+".csv")).open("w",newline="") as stream:
                w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (out/"extended_inventory.csv").open("w",newline="") as stream:
        w=csv.writer(stream);w.writerow(["case","campaign","first","last","queries","local","missing"]);w.writerows(table)

if __name__=="__main__":
    audit(Path(sys.argv[1]),ROOT/"runs/extended",sys.argv[2] if len(sys.argv)>2 else None)
