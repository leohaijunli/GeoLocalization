"""RC7.2. Try inertial tiles even for wide priors, then shifted support, then global."""
from pathlib import Path
import sys
import json
from experiments.rc7_shift_sweep import Sweep, geometry, g, ROOT, QueryCache, CASES, compare, baseline


class FramePairs:
    def __init__(self, detector):
        self.detector = detector
        self.data = {}

    def __getattr__(self, key):
        return getattr(self.detector, key)

    def pairs(self, q, r):
        key = id(q), id(r)
        if key not in self.data:
            self.data[key] = (q, r, self.detector.pairs(q, r))
        return self.data[key][2]


class Tiered(Sweep):
    def __init__(self, model, expand=False, warm=False):
        super().__init__('s375', model)
        self.expand = expand
        self.warm = warm
        self.settings['bootstrap_frames'] = 2 if warm else 1
        self.settings['wide_heading_scan'] = expand
        self.settings.update(min_support=50, min_area=.25, wide_local=True)

    def initializing(self, prior):
        return self.warm and self.count < 2

    def wide_tiles(self, refs, camera, surface, prior):
        return list(range(len(refs)))

    def visual_row(self, *a, **kw):
        self.wide = self.expand and getattr(kw.get('prior'), 'source', None) == 'eskf_wide'
        if self.initializing(kw.get('prior')):
            self.wide = False
            kw['tile_boxes'] = None
        elif kw.get('prior') is not None and kw.get('tile_boxes') is None:
            kw['tile_boxes'] = g.tile_bounds(self.image.shape, self.affine,
                                              g.fv.TILE_METERS, g.fv.STRIDE_METERS)
        self.pairs = FramePairs(a[3])
        row = super().visual_row(*a, **kw)
        row['extra_view']['unique_pairs'] = len(self.pairs.data)
        row['extra_view']['heading_scan'] = self.wide
        assert row['pairs_evaluated'] == len(self.pairs.data)
        return row

    def select(self, i, query, ref, shape):
        if not self.shift:
            return None
        return super().select(i, query, ref, shape)

    def search_extra(self, gray, refs, detector, surface, camera, bounds, minimum,
                     rotations, tile_indices, *args, **kw):
        if self.wide and not self.audit and tile_indices is not None:
            tile_indices = self.wide_tiles(refs, camera, surface, kw['prior'])
        base = (gray, refs, self.pairs, surface, camera, bounds, minimum, rotations, tile_indices)
        if self.audit:
            self.audit['fallback'] = True
            return self.search(*base, *args, **kw)
        self.shift = True
        if tile_indices is None:
            # No inertial prior at initialization. Keep the original global bootstrap.
            return super().search_extra(*base, *args, **kw)
        tried = kw['tried']
        before = tried.copy()
        audit = kw.get('merge_audit')
        local_audit = []
        first = self.search(*base, *args, **dict(kw,merge_audit=local_audit))
        queries = kw['query_cache']
        ranked = g.fv._rank_global_pairs(queries, refs, rotations, list(tile_indices), before)
        if not ranked:
            self.audit = dict(local_only=True)
            if audit is not None:
                audit.extend(local_audit)
            return first
        turn, i = ranked[0]
        count, hull, _ = geometry(self.pairs, queries[turn], refs[i], gray.shape)
        self.shift = not first[0] or count < 50 or hull < .25
        details = dict(inliers=count, hull=hull, strict_local=len(first[0]), local_pairs=first[3])
        if not self.shift:
            self.audit = dict(anchor=int(i), rotation=int(turn), **details)
            if audit is not None:
                audit.extend(local_audit)
            return first
        # Reuse all local matches for the joint PnP solve with one additional tile.
        tried.intersection_update(before)
        result = super().search_extra(*base, *args, **kw)
        self.audit.update(details)
        return result


def main():
    cache = Path.home()/'AppData/Local/Temp/opencode/trailfix-ltc'
    case = CASES[int(sys.argv[1])]
    warm = '--warm' in sys.argv
    expand = '--expand' in sys.argv or warm
    name = 'rc72_warm' if warm else 'rc72_heading' if expand else 'rc72'
    path = ROOT/name/(case+'.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    model = QueryCache(g.RaCoAlikedLightGlueMatcher(cache,1,device='cpu'),ROOT/'pairs'/case)
    run = Tiered(model,expand,warm).evaluate(cache,case,name)
    compare(case,run,baseline())
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(run,allow_nan=False),encoding='utf8')
    tmp.rename(path)


if __name__=='__main__':
    main()

