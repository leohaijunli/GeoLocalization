"""Choose full, unmodified camera frames from the LTC study clips."""
import csv, hashlib, itertools, shutil
import cv2
import numpy as np
from paper_draft.ltc_evidence import HERE, C, W, F, S, FS, SW, SS, footprints, get

def overlap_choice(group):
    # Subtract a common origin before converting projected coordinates to float32.
    sets = [np.array([p['coordinates'][0][:-1] for p in footprints(c)[1]]) for c in group]
    origin = sets[0][0,0]
    sets = [np.ascontiguousarray(b-origin, dtype=np.float32) for b in sets]
    scores = {}
    for i,j in itertools.combinations(range(len(group)), 2):
        def iou(a,b):
            assert cv2.isContourConvex(a) and cv2.isContourConvex(b)
            inter = cv2.intersectConvexConvex(a,b)[0]
            return inter / (cv2.contourArea(a)+cv2.contourArea(b)-inter)
        scores[i,j] = np.array([[iou(a,b) for b in sets[j]] for a in sets[i]])
    def key(ix):
        vals = [v[ix[i],ix[j]] for (i,j),v in scores.items()]
        return min(vals), sum(vals)/len(vals)
    idx = max(itertools.product(range(12), repeat=len(group)),key=key)
    print(group,idx,key(idx), [round(v[idx[i],idx[j]],5) for (i,j),v in scores.items()])
    return list(zip(group,idx))

def publish():
    dest=HERE/'photos'
    dest.mkdir(exist_ok=True)
    rows=[]
    for panel,selection in [('first',[(c,0) for c in (W,F,S)]),('regional',[(c,16) for c in (W,F,S)]),
                            ('forest',overlap_choice([F,FS])),('suburban',overlap_choice([SW,S,SS]))]:
        for case,t in selection:
            info=get(C/case/'inputs.json')
            f=info['camera']['frames'][t]
            src=C/case/f['file']
            assert hashlib.sha256(src.read_bytes()).hexdigest()==f['sha256']
            name=info['campaign']+'_'+str(f['frame'])+'.png'
            target=dest/name
            if not target.exists(): shutil.copyfile(src,target)
            assert hashlib.sha256(target.read_bytes()).hexdigest()==f['sha256']
            rows.append([panel,case,info['campaign'],f['frame'],t,f['timestamp_us'],name,f['sha256']])
            print(panel,case,f['frame'],t)
    with (dest/'frames.csv').open('w',newline='',encoding='utf8') as out:
        writer=csv.writer(out)
        writer.writerow(['panel','clip','flight','frame','query_index','timestamp_us','file','sha256'])
        writer.writerows(rows)
if __name__=='__main__':
    publish()
