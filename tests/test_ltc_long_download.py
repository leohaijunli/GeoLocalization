import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile
import requests
from experiments import ltc_long_download as dl


def response(body,status,**headers):
    r=requests.Response()
    r.status_code=status
    r.raw=io.BytesIO(body)
    r.headers.update({'Content-Length':str(len(body)),'ETag':'"v1"',**headers})
    return r


class Transfer(unittest.TestCase):
    def test_resume_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'stream.csv'
            (Path(tmp)/'stream.csv.part').write_bytes(b'abc')
            dl.save(Path(tmp)/'stream.csv.part.json',dict(url='data',size=6,tag='"v1"'))
            session=Mock()
            session.get.return_value=response(b'def',206,**{'Content-Range':'bytes 3-5/6'})
            for _ in range(2):
                dl.fetch(session,'data',f,10,6,dl.digest(b'abcdef'))
            self.assertEqual(session.get.call_count,1)
            self.assertEqual(session.get.call_args.kwargs['headers']['Range'],'bytes=3-')
            self.assertEqual(f.read_bytes(),b'abcdef')

    def test_no_append_when_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'stream.csv'
            (Path(tmp)/'stream.csv.part').write_bytes(b'abc')
            dl.save(Path(tmp)/'stream.csv.part.json',dict(url='data',size=6,tag='"old"'))
            session=Mock()
            session.get.return_value=response(b'new-file',200)
            dl.fetch(session,'data',f,10)
            self.assertEqual(f.read_bytes(),b'new-file')

    def test_archive_and_clock(self):
        base=dl.HOME/'water_winter_65s'
        if not (base/'75100.png').exists():
            self.skipTest('No local LTC images')
        ts,anchors=dl.timeline(dl.CASES['water'])
        self.assertEqual((len(ts),len(anchors)),(3251,66))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frames.zip'
            with ZipFile(path,'w') as z:
                for i in range(75100,75104):
                    z.write(base/f'{i}.png',f'{i}.png')
            data=path.read_bytes()
            def get(url,headers,**kw):
                lo,hi=headers['Range'][6:].split('-')
                a,b=(int(lo),int(hi)+1) if lo else (len(data)-int(hi),len(data))
                return response(data[a:b],206,**{'Content-Range':f'bytes {a}-{b-1}/{len(data)}'})
            session=Mock()
            session.get.side_effect=get
            with ZipFile(dl.ZipRanges(dl.BlockSource('zip',session))) as z:
                self.assertEqual(z.read('75100.png'),(base/'75100.png').read_bytes())

    def test_reference_slice(self):
        ref=dl.OLD/'long_assets'/'ins-slice-water_long_31s.csv'
        if not ref.exists():
            self.skipTest('No cached LTC INS')
        ts,_=dl.timeline(dl.CASES['water'])
        snippet=dl.csv_window(dl.Local(ref,'local'),int(ts[100]),int(ts[1100]))
        dl.parse_reference(snippet,ts[100:1101])
