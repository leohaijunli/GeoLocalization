"""Print only complete, input-verified trials. Include the unchanged RC7 control."""
from contextlib import redirect_stdout
import io
import json
from experiments.rc7_shift_sweep import ROOT, CASES, MODES, baseline, compare
from experiments.check_rc6 import metrics

def report():
    spec=baseline()
    print('mode case RMSE peak within10 added PASS')
    for mode in ['rc6',*MODES]:
        folder = ROOT/'rc7_shift_v1'/mode
        if mode=='rc6':
            folder=ROOT/'ablation_rc5_v1/no_shore'
        if mode=='s250':
            folder=ROOT/'rc7_tiles/shift'
        for case in CASES:
            path=folder/(case+'.json')
            if not path.exists():
                continue
            run=json.loads(path.read_text(encoding='utf8'))
            with redirect_stdout(io.StringIO()):
                ok=compare(case,run,spec,verify=mode=='rc6')
            errors=run['errors_m']
            added=sum('crop_px' in j['visual'].get('extra_view',{}) for j in run['jobs'])
            print(mode,case.split('_')[0],*(round(x,4) for x in metrics(errors)),
                  sum(e<=10 for e in errors),added,ok)

if __name__=='__main__':
    report()
