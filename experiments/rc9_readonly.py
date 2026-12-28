"""Read-only replay of RaCo caches. Never write misses as measurements."""
from contextlib import contextmanager
from unittest.mock import patch
import onnxruntime as ort
import numpy as np
from experiments import rc9a3 as replay
from trailfix.core.matcher import RACO_ALIKED_MODELS,RaCoAlikedLightGlueMatcher
from trailfix.core.types import Features


class Missing(Exception):
    pass


class Metadata:
    model_id=RaCoAlikedLightGlueMatcher.model_id
    rotation_equivariant=False
    provider='CPUExecutionProvider'
    runtime=ort.__version__
    model_sha256={k:v[1] for k,v in RACO_ALIKED_MODELS.items()}

    def __init__(self,*args,**kwargs):
        pass

    def features(self,*args):
        raise Missing()

    def pairs(self,*args):
        raise Missing()


class Readonly(replay.QueryCache):
    def features(self,*args,**kwargs):
        try:
            return super().features(*args,**kwargs)
        except Missing:
            return Features(np.empty((0,2)),np.empty((0,2)),np.empty((0,0)))

    def pairs(self,q,r):
        try:
            if not len(q.xy) or not len(r.xy):
                raise Missing()
            return super().pairs(q,r)
        except Missing:
            self.misses+=1
            return np.empty((0,2)),np.empty((0,2))


@contextmanager
def offline():
    original = replay.g.fv._rank_global_pairs
    def rank(queries, refs, rotations, indices, tried):
        available = [t for t in rotations if len(queries[t].xy)]
        tiles = [i for i in indices if len(refs[i].xy)]
        return original(queries, refs, available, tiles, tried)
    with patch.object(replay.g,'RaCoAlikedLightGlueMatcher',Metadata),patch.object(replay,'QueryCache',Readonly),patch.object(replay.g.fv,'_rank_global_pairs',rank):
        yield
