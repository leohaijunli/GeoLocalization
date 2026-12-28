"""Validate RC9-A sampling and ZIP ranges using only real LTC data."""
import io
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np
from experiments.rc9a import CACHE, SITES, REVISITS, BufferedSource, ZipRanges, Source, read, read_rows, prepare


class TestRC9LTC(unittest.TestCase):
    def test_timestamps(self):
        for case in SITES+REVISITS:
            data = CACHE/case/'inputs.json'
            if not data.exists():
                self.skipTest('LTC not installed')
            info = read(data)
            frames = info['camera']['frames']
            indices = list(range(frames[0]['frame'],frames[-1]['frame']+1))
            lookup = read_rows(CACHE/info['campaign']/'camera.csv','index',set(indices))
            ts = np.array([int(lookup[i]['timestamp']) for i in indices])
            np.testing.assert_array_equal(ts[::50],[r['timestamp_us'] for r in frames])
            for stride in (1,2,5,10,50):
                dt = np.diff(ts[::stride])
                self.assertLessEqual(np.max(abs(dt-stride*20000)),1000)
            print(case,len(ts),len(ts[::5]),'50Hz/10Hz')

    def test_range_reader(self):
        if not (CACHE/SITES[0]/'inputs.json').exists():
            self.skipTest('LTC not installed')
        paths,_ = prepare(SITES[0],1)
        stream = io.BytesIO()
        with ZipFile(stream,'w') as z:
            for i,p in paths.items():
                z.write(p,str(i))
        raw = stream.getvalue()
        src = BufferedSource('https://example.invalid/fixture.zip',None)
        src.local = False
        src.size = len(raw)
        with patch.object(Source,'get',side_effect=lambda i,j=None: raw[i:j]) as mock:
            with ZipFile(ZipRanges(src)) as z:
                for i,p in paths.items():
                    self.assertEqual(z.read(str(i)),p.read_bytes())
            self.assertLess(mock.call_count,len(paths))

if __name__=='__main__':
    unittest.main()
