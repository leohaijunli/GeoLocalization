"""Continuous LTC 65 s replay. Cache only missing PNG members and INS ranges."""
import json,shutil,sys,time,zlib
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile
import requests
import numpy as np
from experiments.rc73 import Adaptive,g,ROOT,QueryCache
from lab.ltc.ltc_forest_cases import FOREST_LONG
from lab.ltc.ltc_forest_map import build
from lab.ltc.ltc_forest_inputs import Ranges,ZipRanges,FOREST_CODES,PIXELS,csv_window
from lab.ltc.ltc_forest_score import parse_reference
from experiments.plan_extended import read_rows

C=Path.home()/'AppData/Local/Temp/opencode/trailfix-ltc'
case=replace(FOREST_LONG,name='forest_winter_65s',first=109200,last=112450,
             bounds=(357850,5613000,359050,5615900))
folder=C/case.name
raw=C/case.campaign
ref=C/'long_assets'/('ins-slice-'+case.name+'.csv')
result=ROOT/'rc8_long'/(case.name+'.json')


class Source(Ranges):
    """Use a local download when present, otherwise retry bounded HTTP requests."""
    def __init__(self,url,session):
        super().__init__(url,session)
        self.path=Path.home()/'Downloads'/url.rsplit('/',1)[-1]
        self.local=self.path.is_file()
        if self.local:
            self.size=self.path.stat().st_size
        print('Local' if self.local else 'Remote',self.path.name,flush=True)

    def get(self,start,stop=None):
        if self.local:
            with self.path.open('rb') as f:
                f.seek(max(0,self.size+start) if start<0 else start)
                return f.read(-1 if stop is None else stop-start)
        for attempt in range(4):
            try:
                return super().get(start,stop)
            except OSError as exc:
                if attempt==3: raise
                print('Retry',attempt+1,exc,flush=True)
                time.sleep(2**attempt)


def write_complete(path,data):
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_bytes(data)
    tmp.replace(path)


def fetch_frames(frames):
    for chunk in [case.chunk,case.chunk-1,case.chunk+1]:
        missing=[r for r in frames if 'sha256' not in r]
        if not missing: return
        url=case.base+f'images/{case.campaign}_images_{chunk:05d}.zip'
        with requests.Session() as session,ZipFile(ZipRanges(Source(url,session))) as archive:
            for row in missing:
                name=f"{case.campaign}_images/{row['frame']}.png"
                try:
                    member=archive.getinfo(name)
                except KeyError:
                    continue
                dest=folder/Path(name).name
                cached=dest.is_file() and dest.stat().st_size==member.file_size and zlib.crc32(dest.read_bytes())==member.CRC
                if not cached:
                    data=archive.read(member)  # ZipFile checks CRC before committing.
                    write_complete(dest,data)
                row.update(file=dest.name,sha256=g.fingerprint(dest),archive=url)
                print('Cached' if cached else 'Saved',dest.name,flush=True)
    if any('sha256' not in r for r in frames):
        raise ValueError('Missing frames after checking adjacent archives')


def stage():
    folder.mkdir(exist_ok=True)
    ids=list(range(case.first,case.last+1,50))
    clock=read_rows(raw/'camera.csv','index',set(ids))
    sem=read_rows(raw/'semantic_coverage.csv','image_index',set(ids))
    frames=[dict(frame=i,timestamp_us=int(clock[i]['timestamp']),
                 forest_fraction=sum(int(sem[i][k]) for k in FOREST_CODES)/PIXELS) for i in ids]
    ts=np.array([r['timestamp_us'] for r in frames])
    assert len(ts)==66 and np.max(abs(np.diff(ts)-1000000))<1000
    print('duration',np.ptp(ts)/1e6,flush=True)
    if not (folder/'map.json').exists():
        build(C,folder,False,case)
    original=C/FOREST_LONG.name
    for f in ['camera.json','extrinsics.json','imu_noise.json']:
        shutil.copyfile(original/f,folder/f)
    old=json.loads((original/'inputs.json').read_bytes())
    known={r['frame']:r for r in old['camera']['frames']}
    for r in frames:
        i=r['frame']
        if i in known:
            file=folder/f'{i}.png'
            shutil.copyfile(original/file.name,file)
            assert g.fingerprint(file)==known[i]['sha256'] and known[i]['timestamp_us']==r['timestamp_us']
            r.update(file=file.name,sha256=known[i]['sha256'])
    imu=folder/'imu.csv'
    with imu.open('w',newline='') as out:
        header='timestamp,gyro.x,gyro.y,gyro.z,accel.x,accel.y,accel.z\n'
        with (Path.home()/'Downloads/imu.csv').open() as stream:
            names=next(stream).strip().split(',')
            cols=[names.index(k) for k in header.strip().split(',')]
            ok=[names.index('imu_status.'+k) for k in ('imu_status','imu_accels_in_range','imu_gyros_in_range')]
            out.write(header)
            for line in stream:
                t=int(line.split(',',2)[1])
                if t<ts[0]-15000: continue
                if t>ts[-1]+15000: break
                v=line.strip().split(',')
                if all(v[j]=='True' for j in ok):
                    out.write(','.join(v[j] for j in cols)+'\n')
    data=g.load_imu(imu,ts[0])
    assert data.t[0]<=0 and data.t[-1]>=np.ptp(ts)/1e6
    print('IMU',len(data.t),'missing images',len(frames)-len(known),flush=True)
    if not ref.exists():
        with requests.Session() as s:
            source=Source(case.base+'ins.csv',s)
            lines=[]
            for k in range(0,len(ts)-1,24):
                piece=csv_window(source,int(ts[k]),int(ts[min(k+24,len(ts)-1)])).splitlines()
                if not lines: lines.append(piece[0])
                lines.extend(piece[1:])
            text=lines[0]+'\n'+'\n'.join(sorted(set(lines[1:]),key=lambda l:int(l.split(',')[1])))+'\n'
            parse_reference(text,ts)
            ref.parent.mkdir(parents=True,exist_ok=True)
            write_complete(ref,text.encode('ascii'))
    parse_reference(ref.read_text('ascii'),ts)
    print('INS verified',flush=True)
    fetch_frames(frames)
    manifest=dict(campaign=case.campaign,case=case.name,map_bounds=case.bounds,
                  camera=dict(frames=frames),imu=dict(sha256=g.fingerprint(imu)))
    write_complete(folder/'inputs.json',json.dumps(manifest,indent=2).encode())


if __name__=='__main__':
    if sys.argv[1:]==['--download-only']:
        stage()
        print('Ready: 66 frames, INS, IMU and map.',folder)
        sys.exit(0)
    if not result.exists():
        if not (folder/'inputs.json').exists(): stage()
        model=QueryCache(g.RaCoAlikedLightGlueMatcher(C,1,device='cpu'),ROOT/'pairs'/case.name)
        run=Adaptive(model,'fast').evaluate(C,case.name,'rc73_fast')
        assert run['config']==json.loads((g.ROOT/'configs/rc8_navigation.json').read_bytes())['config']
        result.parent.mkdir(exist_ok=True)
        tmp=result.with_suffix('.tmp')
        tmp.write_text(json.dumps(run,allow_nan=False))
        tmp.rename(result)
    r=json.loads(result.read_bytes())
    print(r['metrics'],r['availability'],r['success10'])
