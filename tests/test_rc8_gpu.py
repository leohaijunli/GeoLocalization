import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from experiments import rc8_gpu as gpu


class RC8GpuTests(unittest.TestCase):
    def test_no_silent_cpu(self):
        with patch.object(gpu.ort, "get_available_providers", return_value=["CPUExecutionProvider"]):
            for device in gpu.PROVIDERS:
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    gpu.prepare(Path("."), device)

    def test_gpu_transfers_alone_are_insufficient(self):
        for backend in gpu.PROVIDERS.values():
            def node(provider, op):
                return {"cat": "Node", "args": {"provider": provider, "op_name": op}}
            trace = [node(backend, "MemcpyToHost"), node("CPUExecutionProvider", "MatMul")]
            with self.assertRaisesRegex(RuntimeError, "No compute"):
                gpu.profile_counts(trace, backend)
            trace.append(node(backend, "MatMul"))
            self.assertEqual(gpu.profile_counts(trace, backend), {backend: 1, "CPUExecutionProvider": 1})

    def test_incomplete_long_clip_stops_before_inference(self):
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(FileNotFoundError, "0/66"):
                gpu.check_data(Path(root), gpu.LONG, None)

    def test_one_timestamp_cannot_be_scored(self):
        with patch("sys.argv", ["rc8_gpu", "--limit", "1"]), patch("sys.stderr"):
            with self.assertRaises(SystemExit) as stop:
                gpu.main()
            self.assertEqual(stop.exception.code, 2)

    def test_replay_clock_and_wall_clock_are_distinct(self):
        spec = json.loads((gpu.g.ROOT / "configs/rc8_navigation.json").read_bytes())
        model = SimpleNamespace(provider=gpu.PROVIDERS["dml"], reset_progress=lambda: None,
                                matches=2, extractions=4)
        result = dict(config=spec["config"], provider=model.provider, cache_hit=False,
                      jobs=[dict(capture=i, measured_s=2., visual={"pairs_evaluated": 1})
                            for i in range(2)], positions=[None, [0., 0.]],
                      counts={"accepted": 1}, metrics={}, success10=.5)
        with TemporaryDirectory() as tmp, patch.object(gpu.Adaptive, "evaluate", return_value=result), \
                patch.object(gpu, "perf_counter", side_effect=[1., 6.]):
            r = gpu.replay(Path(tmp), gpu.CASES[0], Path(tmp), model, {}, limit=2)
            self.assertEqual(r["execution"]["query_hz"], 1.)
            self.assertEqual(r["execution"]["absolute_equiv_hz"], .5)
            self.assertEqual(r["execution"]["nav_equiv_hz"], .5)
            self.assertEqual(r["execution"]["visual_queries_per_s"], .5)
            self.assertEqual(r["execution"]["wall_outputs_per_s"], .2)
