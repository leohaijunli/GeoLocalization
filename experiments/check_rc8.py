from pathlib import Path
import json,hashlib
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    return json.loads(Path(p).read_bytes())
def verify():
    b=read('configs/rc8_navigation.json')
    for p,h in b['files'].items():
        if digest(p)!=h:
            raise ValueError(p)
    for case,record in b['cases'].items():
        p=Path(b['source'])/(case+'.json')
        if digest(p)!=record['sha256'] or read(p)['config']!=b['config']:
            raise ValueError(case)
    print(b['tag'],b['metrics'])
if __name__=='__main__':
    verify()
