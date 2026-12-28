"""Capture only map correspondences actually computed by the frozen RC8 replay."""
from argparse import ArgumentParser
import numpy as np
from experiments.rc8_3d import CACHE, SITES, REVISITS, read, source, check_rc8
from experiments.rc73 import Adaptive, QueryCache, ROOT, g

OUT = g.ROOT / 'runs/rc9a'


class Capture(Adaptive):
    def visual_row(self, *args, **kwargs):
        row = super().visual_row(*args, **kwargs)
        matches = [pair for _, _, pair in self.pairs.data.values() if len(pair[0])]
        if matches:
            self.seeds[row['frame']] = tuple(np.vstack(items) for items in zip(*matches))
        return row


def capture(case, model):
    old = read(source(case))
    runner = Capture(QueryCache(model, ROOT / 'pairs' / case), 'fast')
    runner.seeds = {}
    result = runner.evaluate(CACHE, case, 'rc73_fast')
    for key in ('config','inputs','models','reference_hash','delay_s'):
        if result[key] != old[key]:
            raise ValueError(key)
    arrays = dict(baseline=g.fingerprint(source(case)))
    for cur, ref, p, q in zip(result['jobs'],old['jobs'],result['positions'],old['positions'],strict=True):
        frame = cur['visual']['frame']
        if frame != ref['visual']['frame'] or cur['result'] != ref['result'] or (p is None)!=(q is None):
            raise ValueError(frame)
        if p is not None:
            np.testing.assert_allclose(p,q,rtol=0,atol=1e-6)
        if cur['result']=='accepted' and frame in runner.seeds:
            arrays[str(frame)] = np.column_stack(runner.seeds[frame])
    OUT.mkdir(parents=True,exist_ok=True)
    tmp = OUT / (case+'.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(OUT / (case+'.npz'))
    print('Verified RC8',case,len(arrays)-1,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=SITES+REVISITS,action='append')
    args=parser.parse_args()
    check_rc8.verify()
    model=g.RaCoAlikedLightGlueMatcher(CACHE,1,device='cpu')
    for case in args.case or SITES+REVISITS:
        capture(case,model)
