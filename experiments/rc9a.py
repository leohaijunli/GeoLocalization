"""RC9-A standalone tracking evaluation on real LTC images, with optional ZIP staging."""
import argparse
import json
import shutil
import zlib
from time import perf_counter
from zipfile import ZipFile
from collections import Counter
import requests
import cv2
import numpy as np
from experiments.rc9_capture import OUT, g, CACHE, SITES, REVISITS, read, source
from experiments.rc9_tracking import support, propagate
from experiments.rc8_3d import OUT as OLD
from experiments.rc8_ltc65 import Source, ZipRanges, write_complete, read_rows
from lab.ltc.ltc_visual_recall import reference_at_keyframes
from lab.ltc.ltc_flight_overview import height_transform, GEOID_NAME


class BufferedSource(Source):
    """Amortize per-request latency for adjacent ZIP members with bounded reads."""
    start = 0
    block = b''

    def get(self, start, stop=None):
        if stop is None or self.local:
            return super().get(start,stop)
        if not (self.start <= start and stop <= self.start+len(self.block)):
            self.block = super().get(start,min(self.size,max(stop,start+8_000_000)))
            self.start = start
        return self.block[start-self.start:stop-self.start]


def prepare(case, hz, fetch=False):
    if fetch and hz!=50:
        raise ValueError("Fetch original 50 Hz only, then subsample offline")
    data = CACHE / case
    manifest = read(data/'inputs.json')
    campaign = manifest['campaign']
    archive = manifest['camera']
    original = {row['frame']: row for row in archive['frames']}
    ids = list(range(min(original), max(original)+1, 50//hz))
    root = OUT/'frames'/campaign
    files = {i: (data if i in original else root)/f'{i}.png' for i in ids}
    missing = [i for i in ids if not files[i].is_file()]
    if missing and not fetch:
        raise FileNotFoundError(f'{case}: missing {len(missing)} frames at {hz} Hz, use --fetch')
    index = root / (case+'.json')
    checks = read(index) if index.exists() else {}
    for i in ids:
        if i not in original and i not in missing and checks.get(str(i)) != g.fingerprint(files[i]):
            missing.append(i)
    if missing and not fetch:
        raise ValueError('Unverified frames. Resume with --hz 50 --fetch')
    if missing:
        print(case, '50 Hz, total frames', len(ids), 'to verify or fetch', len(missing), flush=True)
        root.mkdir(parents=True, exist_ok=True)
        with requests.Session() as session:
            src = BufferedSource(archive['url'],session)
            with ZipFile(ZipRanges(src)) as z:
                if archive.get('archive_bytes') and src.size != archive['archive_bytes']:
                    raise ValueError('LTC archive size changed')
                members = {i:z.getinfo(f'{campaign}_images/{i}.png') for i in ids}
                if any(not 0 < m.file_size <= 3000000 for m in members.values()):
                    raise ValueError("Unexpected ZIP member size")
                # Validate campaign identity against all previously verified keyframes.
                for i in original:
                    if zlib.crc32(files[i].read_bytes()) != members[i].CRC:
                        raise ValueError(f'Archive mismatch at {i}')
                need = sum(members[i].file_size for i in missing)
                if shutil.disk_usage(root).free < need+512*1024**2:
                    raise OSError(f'Insufficient space for {need} bytes plus 512 MiB reserve')
                for n,i in enumerate(sorted(missing,key=lambda j:members[j].header_offset),1):
                    if i in original:
                        raise FileNotFoundError(files[i])
                    m = members[i]
                    if not files[i].exists() or zlib.crc32(files[i].read_bytes())!=m.CRC:
                        write_complete(files[i],z.read(m))
                    checks[str(i)]=g.fingerprint(files[i])
                    if n%25==0 or n==len(missing):
                        write_complete(index,json.dumps(checks).encode())
                        print('Verified',n,'/',len(missing),flush=True)
    for i, row in original.items():
        if g.fingerprint(files[i]) != row['sha256']:
            raise ValueError(files[i])
    clock = read_rows(CACHE/campaign/'camera.csv','index',set(ids))
    stamps = np.array([int(clock[i]['timestamp']) for i in ids])
    if any(stamps[j]!=original[i]['timestamp_us'] for j,i in enumerate(ids) if i in original):
        raise ValueError('Anchor timestamp mismatch')
    if np.max(abs(np.diff(stamps)-1e6/hz)) > 1000:
        raise ValueError('Unexpected camera gap')
    return files, stamps


def evaluate(case, hz, fetch):
    files, stamps = prepare(case,hz,fetch)
    data = CACHE/case
    base = read(source(case))
    for name, digest in base['inputs'].items():
        if g.fingerprint(data/name) != digest:
            raise ValueError(name)
    camera, info = read(data/'camera.json'), read(data/'map.json')
    bounds = tuple(info['bounds_m'])
    surface = g.MapStore(data/'ortho.tif', data/'dsm.tif',expected_crs=g.MAP_CRS,
        expected_bounds=bounds,expected_ortho_sha256=info['ortho']['sha256'],
        expected_dsm_sha256=info['dsm']['sha256'],cache_dir=OUT/'tiles'/case).load_surface()
    anchors = {j['visual']['frame']:j['visual'].get('camera_pose') for j in base['jobs']
               if j['result']=='accepted'}
    rows = []
    prev = None
    tracks = np.empty((0,4))
    with np.load(OUT/(case+'.npz')) as bank:
        if str(bank['baseline']) != g.fingerprint(source(case)):
            raise ValueError('Rebuild correspondence bank')
        for (i,path), stamp in zip(files.items(), stamps, strict=True):
            frame = cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),0)
            if frame is None or frame.shape != (camera['height'],camera['width']):
                raise ValueError(path)
            if prev is not None:
                t0 = perf_counter()
                tracks, pos, reason = propagate(prev,frame,tracks,surface,camera,bounds)
                rows.append(dict(frame=i,timestamp_us=int(stamp),reason=reason,
                    camera_m=None if pos is None else pos.tolist(),tracks=len(tracks),
                    tracking_ms=1000*(perf_counter()-t0)))
            # Score the incoming prediction BEFORE replacing points at this keyframe.
            if (i-min(files))%50==0:
                tracks = np.empty((0,4))
                if anchors.get(i) and str(i) in bank:
                    tracks = support(bank[str(i)],anchors[i],surface,camera)
            prev = frame
    ins = CACHE/'long_assets'/f'ins-slice-{case}.csv'
    if g.fingerprint(ins)!=base['reference_hash']:
        raise ValueError(ins)
    ext = np.array(read(data/'extrinsics.json')['T_bc'])
    truth = reference_at_keyframes(ins.read_text('ascii'),stamps,ext,height_transform(OLD/GEOID_NAME))[0]
    errors = []
    for row, xyz in zip(rows,truth[1:],strict=True):
        if row['camera_m'] is not None:
            row['error_m'] = float(np.linalg.norm(xyz-row['camera_m']))
            errors.append(row['error_m'])
    stats = dict(case=case,hz=hz,steps=len(rows),valid=len(errors),
                 reasons=Counter(r['reason'] for r in rows),
                 camera_rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                 camera_max_m=max(errors,default=None))
    write_complete(OUT/f'{case}_{hz}hz.json',json.dumps(dict(summary=stats,rows=rows),
                   indent=2,allow_nan=False).encode())
    print(stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=SITES+REVISITS,action='append')
    p.add_argument('--hz',type=int,choices=(1,5,10,25,50),default=10)
    p.add_argument('--fetch',action='store_true',help='Stage full rate only, no simulation')
    args=p.parse_args()
    cv2.setNumThreads(1)
    for case in args.case or (('water_long_31s',) if args.fetch else SITES+REVISITS):
        if args.fetch:
            try:
                paths,times=prepare(case,50,True)
            except OSError as exc:
                raise SystemExit(f'LTC download stopped. Re-run to resume. {exc}') from exc
            print(case,'50 Hz verified',len(paths),'frames', (times[-1]-times[0])/1e6,'s')
        else:
            evaluate(case,args.hz,False)
