"""Causal initialization and projected-footprint search, RC7.2-C controls."""
from pathlib import Path
import sys
import json
import numpy as np
from trailfix.core.matcher import prior_search_plan
from experiments.rc72 import Tiered, g, ROOT, CASES, QueryCache, compare, baseline


class Adaptive(Tiered):
    def __init__(self, model, mode):
        super().__init__(model, True, True)
        self.policy = mode
        self.ready = False
        self.streak = 0
        if mode not in ('init','radius','both','fast'):
            raise ValueError(mode)
        self.settings.update(dynamic=mode not in ('radius','fast'), radius=mode!='init',
                             heading_first=mode=='fast', heading_limit_deg=10, bootstrap_frames=2 if mode in ('radius','fast') else None,
                             sigma_limit_m=25, streak_min=2, min_pnp=20, pad_sigma=3)

    def initializing(self, prior):
        self.sigma = None
        if prior is not None:
            self.sigma = float(np.sqrt(max(0.,np.linalg.eigvalsh(prior.cov_3x3[:2,:2])[-1]))) if prior.cov_3x3 is not None else float(prior.sigma_m)
        if self.policy in ('radius','fast'):
            return super().initializing(prior)
        if self.streak>=2 and self.sigma is not None and self.sigma<=25:
            self.ready = True
        return not self.ready

    def wide_tiles(self, refs, camera, surface, prior):
        if self.policy=='init':
            return super().wide_tiles(refs,camera,surface,prior)
        boxes = g.tile_bounds(self.image.shape,self.affine,g.fv.TILE_METERS,g.fv.STRIDE_METERS)
        _, ids, _ = prior_search_plan(prior,boxes,camera,surface,max_tiles=None,
                                      min_pad_m=max(50.,3*self.sigma), k_sigma=0.)
        self.size = len(ids) if ids else len(refs)
        return sorted(ids) if ids else list(range(len(refs)))

    def visual_row(self,*a,**kw):
        self.size = None
        if self.policy=='fast':
            prior = kw.get('prior')
            kw['prior_heading_fallback_only'] = prior is not None and prior.heading_sigma_deg<=10
        row = super().visual_row(*a,**kw)
        row['extra_view'].update(sigma_m=self.sigma, footprint_tiles=self.size,
            initializing=not self.ready if self.policy not in ('radius','fast') else self.count<=2)
        valid = row['status']=='visual_fix' and row['max_pnp_inliers']>=20
        self.streak = self.streak+1 if valid else 0
        return row


def main():
    cache = Path.home()/'AppData/Local/Temp/opencode/trailfix-ltc'
    case = CASES[int(sys.argv[1])]
    model = QueryCache(g.RaCoAlikedLightGlueMatcher(cache,1,device='cpu'),ROOT/'pairs'/case)
    for mode in sys.argv[2:] or ['radius','init','both']:
        name = 'rc73_'+mode
        path = ROOT/name/(case+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            compare(case,json.loads(path.read_bytes()),baseline())
            continue
        print('BEGIN',case,mode,flush=True)
        run = Adaptive(model,mode).evaluate(cache,case,name)
        compare(case,run,baseline())
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(run,allow_nan=False),encoding='utf8')
        tmp.rename(path)


if __name__=='__main__':
    main()


