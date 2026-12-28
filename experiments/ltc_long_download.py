"""Stage two separate real 50 Hz LTC clips in the project. No estimator is run."""
import argparse
import hashlib
import json
import shutil
import sys
import time
import zlib
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import requests
from lab.ltc.io_utils import fingerprint
from lab.ltc.ltc_forest_cases import FOREST_LONG, WATER_LONG, MapTile
from lab.ltc.ltc_forest_inputs import METADATA, FOREST_CODES, PIXELS, Ranges, ZipRanges, imu_window, csv_window
from lab.ltc.ltc_forest_map import DOP, BDOM, build
from lab.ltc.ltc_forest_score import parse_reference
from experiments.plan_extended import read_rows

ROOT = Path(__file__).resolve().parents[1]
OLD = Path.home()/'AppData/Local/Temp/opencode/trailfix-ltc'
HOME = ROOT/'LTC_Long'
FLIGHT = WATER_LONG.campaign
RAW = HOME/FLIGHT
BASE = WATER_LONG.base
DOWNLOADS = Path.home()/'Downloads'
CASES = {
    'water':replace(WATER_LONG,name='water_winter_65s',last=78350,
                    bounds=(372800,5609200,374100,5612900)),
    'forest':replace(FOREST_LONG,name='forest_winter_65s',first=109200,last=112450,
                     bounds=(357850,5613000,359050,5615900))}
SHORT = {'water':WATER_LONG,'forest':FOREST_LONG}
# Sizes in the project's NRW provider indexes for the additional northern row.
NORTH = {372:(29939573,15251153),373:(22256694,12335418),374:(36535920,16043224)}


def load(p):
    return json.loads(p.read_bytes()) if p.exists() else {}


def put(path, data):
    part=path.with_name(path.name+'.tmp')
    part.write_bytes(data)
    part.replace(path)


def save(path, obj):
    put(path,json.dumps(obj,indent=2,allow_nan=False).encode())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def copy_checked(src,dst,expected=None):
    if not src.is_file():
        return False
    if dst.exists():
        if expected and fingerprint(dst)!=expected:
            raise ValueError(f'Checksum mismatch: {dst}')
        return True
    temp=dst.with_name(dst.name+'.copying')
    shutil.copyfile(src,temp)
    if fingerprint(temp)!=(expected or fingerprint(src)):
        raise ValueError(f'Bad local copy: {src}')
    temp.replace(dst)
    return True


def fetch(session,url,path,cap,expected_size=None,sha=None):
    """Resume an identity-encoded response only when its validator still matches."""
    def check(p):
        n=p.stat().st_size
        return (0<n<=cap and (expected_size is None or n==expected_size)
                and (not sha or fingerprint(p)==sha))
    if path.exists():
        if not check(path):
            raise ValueError(f'Invalid cached file: {path}')
        return
    part=path.with_name(path.name+'.part')
    meta=part.with_name(part.name+'.json')
    for attempt in range(4):
        try:
            saved=load(meta)
            start=part.stat().st_size if part.exists() and saved.get('url')==url and saved.get('tag') else 0
            if start and start==saved['size'] and check(part):
                part.replace(path)
                meta.unlink(missing_ok=True)
                return
            headers={'Accept-Encoding':'identity'}
            if start:
                headers.update({'Range':f'bytes={start}-','If-Range':saved['tag']})
            print('Download',path.name,'from byte',start)
            with session.get(url,headers=headers,stream=True,timeout=(12,60)) as r:
                r.raise_for_status()
                if r.headers.get('Content-Encoding','identity')!='identity':
                    raise ValueError('Expected uncompressed HTTP transfer')
                tag=r.headers.get('ETag') or r.headers.get('Last-Modified')
                if r.status_code==200:
                    start=0
                    size=int(r.headers.get('Content-Length') or expected_size or 0)
                elif (r.status_code==206 and start and tag==saved['tag'] and
                      r.headers.get('Content-Range')==f"bytes {start}-{saved['size']-1}/{saved['size']}"):
                    size=saved['size']
                else:
                    raise ValueError(f'Invalid partial response for {url}')
                if not 0<size<=cap or (expected_size and size!=expected_size):
                    raise ValueError(f'Unexpected size {size} for {url}')
                with part.open('ab' if start else 'wb') as out:
                    save(meta,dict(url=url,size=size,tag=tag))
                    for data in r.iter_content(1024**2):
                        if out.tell()+len(data)>size:
                            raise ValueError('Download exceeds announced size')
                        out.write(data)
                        if out.tell()//(16<<20) != (out.tell()-len(data))//(16<<20):
                            print(f'  {100*out.tell()/size:.1f}%')
            if part.stat().st_size!=size or not check(part):
                raise OSError(f'Incomplete or failed verification: {path.name}')
            part.replace(path)
            meta.unlink(missing_ok=True)
            return
        except (OSError,requests.RequestException) as exc:
            if attempt==3:
                raise
            print('Retry:',exc)
            time.sleep(2**attempt)


class Local:
    def __init__(self,path,url):
        self.path,self.url=path,url
        self.size,self.etag=path.stat().st_size,None

    def get(self,start,stop=None):
        with self.path.open('rb') as f:
            f.seek(self.size+start if start<0 else start)
            return f.read(-1 if stop is None else stop-start)


class BlockSource(Ranges):
    block=b''
    offset=0

    def get(self,start,stop=None):
        if stop is not None and self.offset<=start and stop<=self.offset+len(self.block):
            return self.block[start-self.offset:stop-self.offset]
        for attempt in range(4):
            try:
                if stop is None:
                    return super().get(start)
                buf=super().get(start,min(self.size,max(stop,start+8_000_000)))
                self.offset,self.block=start,buf
                return buf[:stop-start]
            except (OSError,requests.RequestException):
                if attempt==3:
                    raise
                time.sleep(2**attempt)


def timeline(case):
    ids=set(range(case.first,case.last+1))
    clock=read_rows(RAW/'camera.csv','index',ids)
    boxes=read_rows(RAW/'image_bounding_boxes.csv','image_index',ids)
    sem=read_rows(RAW/'semantic_coverage.csv','image_index',set(case.frame_ids))
    ts=np.array([int(clock[i]['timestamp']) for i in sorted(ids)])
    if len(ts)!=case.last-case.first+1 or np.max(abs(np.diff(ts)-20000))>1000:
        raise ValueError('Invalid 50 Hz timeline')
    x,y,X,Y=case.bounds
    for i in ids:
        if any(not (x<=float(boxes[i][c+'_utm_x'])<=X and y<=float(boxes[i][c+'_utm_y'])<=Y)
               for c in ('ul','ur','ll','lr')):
            raise ValueError(f'Outside map bounds: {i}')
    anchors=[dict(frame=i,timestamp_us=int(clock[i]['timestamp']),file=f'{i}.png',
                  forest_fraction=sum(int(sem[i][k]) for k in FOREST_CODES)/PIXELS)
             for i in case.frame_ids]
    return ts,anchors


def sensors(case,ts):
    out=HOME/case.name
    ref=HOME/'long_assets'/('ins-slice-'+case.name+'.csv')
    ref.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        tmp=Path(tmp)
        for name in ('imu.csv','ins.csv'):
            src=Local(RAW/name,BASE+name)
            pieces=[]
            for k in range(0,len(ts)-1,1000):
                a,b=int(ts[k]),int(ts[min(k+1000,len(ts)-1)])
                if name=='imu.csv':
                    file=tmp/f'{k}.csv'
                    imu_window(src,a,b,file)
                    text=file.read_text('ascii')
                else:
                    text=csv_window(src,a,b)
                lines=text.splitlines()
                header=lines[0]
                pieces.extend(lines[1:])
            col=header.split(',').index('timestamp')
            lines=sorted(set(pieces),key=lambda s:int(s.split(',')[col]))
            stamps=np.array([int(s.split(',')[col]) for s in lines])
            if stamps[0]>ts[0] or stamps[-1]<ts[-1] or not np.all(np.diff(stamps)==5000):
                raise ValueError(f'{name}: timestamps do not cover clip at 200 Hz without gaps')
            text=header+'\n'+'\n'.join(lines)+'\n'
            if name=='ins.csv':
                parse_reference(text,ts)
            put(ref if name=='ins.csv' else out/name,text.encode('ascii'))
            print(case.name,name,len(lines),'verified rows')
    return ref


def maps(case,session,online):
    out=HOME/case.name
    previous=OLD/case.name
    if not (out/'map.json').exists() and (previous/'map.json').exists():
        m=load(previous/'map.json')
        if tuple(m['bounds_m'])==case.bounds:
            for key in ('ortho','dsm'):
                f=key+'.tif'
                if not copy_checked(previous/f,out/f,m[key]['sha256']):
                    raise FileNotFoundError(previous/f)
            copy_checked(previous/'map.json',out/'map.json')
    if not (out/'map.json').exists():
        tiles=HOME/'tiles'
        tiles.mkdir(exist_ok=True)
        plan=list(case.tiles)
        if case==CASES['water']:
            plan.extend(MapTile(x,5612,'2023','','') for x in NORTH)
        ready=[]
        for tile in plan:
            hashes=[]
            for j,(name,url,sha) in enumerate(((tile.dop_file,DOP,tile.dop_sha256),
                                                (tile.dsm_file,BDOM,tile.dsm_sha256))):
                dst=tiles/name
                if not dst.exists():
                    copy_checked(OLD/name,dst,sha)
                size=None if sha else NORTH[tile.east][j]
                local=DOWNLOADS/name
                if not dst.exists() and local.is_file() and (
                        (sha and fingerprint(local)==sha) or (size and local.stat().st_size==size)):
                    copy_checked(local,dst,sha)
                if not dst.exists() and not online:
                    continue
                fetch(session,url+name,dst,80_000_000,size,sha)
                hashes.append(sha or fingerprint(dst))
            if len(hashes)==2:
                ready.append(replace(tile,dop_sha256=hashes[0],dsm_sha256=hashes[1]))
        if len(ready)!=len(plan):
            print('Map tile pairs:',len(ready),'/',len(plan))
            return False
        with TemporaryDirectory(dir=out) as tmp:
            build(tiles,Path(tmp),False,replace(case,tiles=tuple(ready)))
            for f in ('ortho.tif','dsm.tif','map.json'):
                (Path(tmp)/f).replace(out/f)
    m=load(out/'map.json')
    if tuple(m['bounds_m'])!=case.bounds or any(
            fingerprint(out/(key+'.tif'))!=m[key]['sha256'] for key in ('ortho','dsm')):
        raise ValueError('Invalid map: '+case.name)
    return True


def images(key,session,online):
    case,short=CASES[key],SHORT[key]
    out=HOME/case.name
    old=OLD/short.name
    bank=ROOT/'runs/rc9a/frames'/FLIGHT
    known=load(bank/(short.name+'.json'))
    known.update({str(r['frame']):r['sha256'] for r in
                  load(old/'inputs.json').get('camera',{}).get('frames',[])})
    index=out/'frames_50hz.json'
    checks=load(index)
    missing=set()
    for i in range(case.first,case.last+1):
        k=str(i)
        f=out/f'{i}.png'
        sha=known.get(k) or checks.get(k)
        if sha and not f.exists():
            for src in (old/f.name,bank/f.name):
                if src.exists() and fingerprint(src)==sha:
                    copy_checked(src,f,sha)
                    break
        if sha and f.exists() and fingerprint(f)==sha:
            checks[k]=sha
        else:
            checks.pop(k,None)
            missing.add(i)
    save(index,checks)
    print(case.name,'verified PNGs',case.last-case.first+1-len(missing),'/',case.last-case.first+1,'. Missing:',len(missing))
    if missing and online:
        for chunk in (case.chunk,case.chunk+1,case.chunk-1):
            if not missing:
                break
            name=f'{FLIGHT}_images_{chunk:05d}.zip'
            url=BASE+'images/'+name
            local=next((p for p in (RAW/name,DOWNLOADS/name) if p.is_file()),None)
            src=Local(local,url) if local else BlockSource(url,session)
            print('Reading',local or url)
            with ZipFile(ZipRanges(src)) as z:
                members={}
                for m in z.infolist():
                    if not m.filename.startswith(FLIGHT+'_images/') or not m.filename.endswith('.png'):
                        continue
                    stem=Path(m.filename).stem
                    if stem.isdigit() and case.first<=int(stem)<=case.last:
                        if not 0<m.file_size<=3_000_000 or int(stem) in members:
                            raise ValueError('Unexpected archive member: '+m.filename)
                        members[int(stem)]=m
                needed=missing.intersection(members)
                if shutil.disk_usage(out).free<sum(members[i].file_size for i in needed)+512*1024**2:
                    raise OSError('Not enough free disk space for the selected frames')
                for i in sorted(needed,key=lambda i:members[i].header_offset):
                    m=members[i]
                    dst=out/f'{i}.png'
                    data=dst.read_bytes() if dst.is_file() else b''
                    if len(data)!=m.file_size or zlib.crc32(data)!=m.CRC:
                        data=z.read(m)
                    sha=digest(data)
                    if not data.startswith(b'\x89PNG\r\n\x1a\n') or known.get(str(i),sha)!=sha:
                        raise ValueError('Unexpected frame '+str(i))
                    if not dst.exists() or fingerprint(dst)!=sha:
                        put(dst,data)
                    checks[str(i)]=sha
                    missing.remove(i)
                    if len(missing)%25==0:
                        save(index,checks)
                        print(case.name,case.last-case.first+1-len(missing),'/',case.last-case.first+1,'')
                save(index,checks)
        if missing:
            raise ValueError(f'{len(missing)} missing frames, first {min(missing)}')
    return checks


def stage(key,session,online):
    case=CASES[key]
    out=HOME/case.name
    out.mkdir(exist_ok=True)
    ts,anchors=timeline(case)
    for name in ('camera.json','extrinsics.json','imu_noise.json'):
        copy_checked(RAW/name,out/name,fingerprint(RAW/name))
    ref=sensors(case,ts) if all((RAW/n).exists() for n in ('imu.csv','ins.csv')) else None
    checks=images(key,session,online)
    map_ok=maps(case,session,online)
    if ref is None:
        return False
    if len(checks)!=3251 or not map_ok:
        return False
    for row in anchors:
        row['sha256']=checks[str(row['frame'])]
    save(out/'inputs.json',dict(campaign=FLIGHT,case=case.name,map_bounds=case.bounds,
        camera=dict(frames=anchors,hz=50,first=case.first,last=case.last,
                    index='frames_50hz.json',anchor_hz=1),
        imu=dict(file='imu.csv',sha256=fingerprint(out/'imu.csv')),
        reference=dict(file=ref.relative_to(HOME).as_posix(),sha256=fingerprint(ref))))
    print('READY',out,'3251 images, 66 anchor frames, IMU, INS, map, calibration')
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['both',*CASES],default='both')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--reuse-only',action='store_true',help='Copy existing data without network')
    mode.add_argument('--check',action='store_true',help='Check local data without writing')
    args=parser.parse_args()
    keys=list(CASES) if args.case=='both' else [args.case]
    print('Destination:',HOME)
    if args.check:
        return check(keys)
    RAW.mkdir(parents=True,exist_ok=True)
    with requests.Session() as session:
        for rel in METADATA:
            name=Path(rel).name
            dest=RAW/name
            if not dest.exists() and not copy_checked(OLD/FLIGHT/name,dest):
                if args.reuse_only:
                    raise FileNotFoundError(name)
                fetch(session,BASE+rel,dest,60_000_000)
        if args.reuse_only:
            for key in keys:
                stage(key,session,False)
            print('Local staging finished. Run normally to download missing files.')
            return 0
        for name in ('imu.csv','ins.csv'):
            dest=RAW/name
            if not dest.exists():
                local=DOWNLOADS/name
                if local.is_file():
                    with local.open('rb') as f:
                        header=f.readline()
                        first=int(f.readline().split(b',')[1])
                    if (abs(first-1645614010019959)<120_000_000 and
                        (b'gyro.x' if name=='imu.csv' else b'longitude') in header
                        and local.stat().st_size>250_000_000):
                        copy_checked(local,dest)
            fetch(session,BASE+name,dest,400_000_000,278248128 if name=='imu.csv' else None)
        failed=[]
        for key in keys:
            try:
                if not stage(key,session,True):
                    raise RuntimeError('Incomplete '+key)
            except Exception as exc:
                print('Incomplete:',key,exc)
                failed.append(key)
        if failed:
            raise RuntimeError('Failed clips: '+', '.join(failed))
    return check(keys)


def check(keys):
    ok=True
    for key in keys:
        case=CASES[key]
        out=HOME/case.name
        hashes=load(out/'frames_50hz.json')
        count=sum(str(i) in hashes and (out/f'{i}.png').is_file() and
                  fingerprint(out/f'{i}.png')==hashes[str(i)] for i in range(case.first,case.last+1))
        m=load(out/'map.json')
        manifest=load(out/'inputs.json')
        ready=count==3251 and bool(manifest) and bool(m)
        if ready:
            ts,anchors=timeline(case)
            ready=all((out/n).is_file() and fingerprint(out/n)==fingerprint(RAW/n)
                      for n in ('camera.json','extrinsics.json','imu_noise.json'))
            ready &= all(fingerprint(out/(n+'.tif'))==m[n]['sha256'] for n in ('ortho','dsm'))
            ready &= tuple(m['bounds_m'])==case.bounds
            ready &= manifest['camera']['frames']==[dict(a,sha256=hashes[str(a['frame'])]) for a in anchors]
            ready &= fingerprint(out/'imu.csv')==manifest['imu']['sha256']
            ready &= fingerprint(HOME/'long_assets'/('ins-slice-'+case.name+'.csv'))==manifest['reference']['sha256']
        print(case.name, count,'/ 3251 verified images, map manifest:',bool(m),'READY' if ready else 'INCOMPLETE')
        ok &= ready
    for name in ('imu.csv','ins.csv'):
        print(name,'present' if (RAW/name).is_file() else 'missing')
        ok &= (RAW/name).is_file()
    return 0 if ok else 1


if __name__=='__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit('Stopped. Run again to resume.')
    except Exception as exc:
        sys.exit(f'{type(exc).__name__}: {exc}. Run again to resume.')
