"""Generate measured LTC paper plots and numerical evidence without network access."""
from pathlib import Path
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from lab.ltc.ltc_forest_score import parse_reference
from experiments.plan_extended import read_rows

HERE = Path(__file__).resolve().parent
C = Path(os.environ.get('LTC_CACHE',Path.home()/'AppData/Local/Temp/opencode/trailfix-ltc'))
R = HERE.parent/'runs/real'
W,F,S = 'water_long_31s','forest_long_31s','suburb_long_31s'
FS,SS,SW = 'forest_summer_11s','suburb_summer_11s','suburb_winter_11s'
sites = [W,F,S]
seasons = [F,FS,SW,S,SS]
names = ['Shoreline','Forest','Suburb']
colors = ['#007D77','#C05B23','#295797']
ink = '#172F44'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#A7B9C3','axes.spines.top':False,'axes.spines.right':False})
def get(p):
    return json.loads(p.read_bytes())

def load(case,arm='proposed'):
    f = R/('rc73_fast' if case in sites and arm=='proposed' else 'paper_ltc/'+arm)/(case+'.json')
    return get(f)

def save(fig,name):
    fig.savefig(HERE/(name+'.png'),dpi=230,bbox_inches='tight',pad_inches=.045,facecolor='white')
    plt.close(fig)

def footprints(case):
    record=get(C/case/'inputs.json')
    frames=record['camera']['frames'][:12]
    ts=np.array([f['timestamp_us'] for f in frames])
    boxes=read_rows(C/record['campaign']/'image_bounding_boxes.csv','image_index',{f['frame'] for f in frames})
    xy,qa=parse_reference((C/'long_assets'/('ins-slice-'+case+'.csv')).read_text('ascii'),ts)
    polygons=[]
    for f in frames:
        b=boxes[f['frame']]
        coords=[[float(b[k+'_utm_'+a]) for a in 'xy'] for k in ('ul','ur','lr','ll')]
        polygons.append({'type':'Polygon','coordinates':[coords+[coords[0]]]})
    print(case,'12-frame path m',round(qa['reference_sampled_path_length_m'],1))
    return xy,polygons

def season_map():
    fig,axes=plt.subplots(1,2,figsize=(9,3.65),layout='constrained')
    footprints_data={}
    for ax,group,site in zip(axes,[[F,FS],[SW,S,SS]],['Forest','Suburb']):
        union={}
        data={c:footprints(c) for c in group}
        coords=np.vstack([p['coordinates'][0] for xy,polys in data.values() for p in polys])
        x,y=np.floor(coords.min(axis=0)); x1,y1=np.ceil(coords.max(axis=0))
        for c in group:
            xy,polys=data[c]
            mask=rasterize(polys,out_shape=(int(y1-y),int(x1-x)),transform=from_origin(x,y1,1,1),fill=0,default_value=1)
            union[c]=mask
            col=colors[0 if c in [F,SW] else 1 if c in [FS,SS] else 2]
            label='Winter' if c in [F,SW] else 'Summer' if c in [FS,SS] else 'Autumn'
            for p in polys:
                u,v=np.array(p['coordinates'][0]).T
                ax.fill(u-x,v-y,facecolor=col,edgecolor=col,alpha=.09,lw=.5)
            ax.plot(xy[:,0]-x,xy[:,1]-y,'o-',color=col,ms=3,lw=1.6,label=label)
            ax.scatter(*((xy[0]-[x,y])),s=55,marker='s',color=col,zorder=5)
        for i,a in enumerate(group):
            for b in group[i+1:]:
                score=float(np.sum(union[a]&union[b])/np.sum(union[a]|union[b]))
                footprints_data[a+' / '+b]=score
                print(a,b,'IoU',round(100*score,2))
        ax.set_title(site,loc='left',weight='bold')
        ax.set(aspect='equal',xlabel='East (m)',ylabel='North (m)')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.21),frameon=False,ncol=len(group),fontsize=9,handlelength=1.4,columnspacing=1)
    save(fig,'ltc_revisit_footprints')
    return footprints_data

def regions():
    fig,ax=plt.subplots(3,1,figsize=(9,5.3),layout='constrained',sharex=True,sharey=True)
    for a,n,c,col in zip(ax,names,sites,colors):
        d=load(c)
        a.set_axisbelow(True)
        a.grid(axis='y',color='#DEE6EB',lw=.7)
        a.axhline(10,color='#943846',lw=1,ls='--')
        a.plot(np.arange(32),d['errors_m'],'o-',ms=3.7,lw=1.5,color=col)
        for i,j in enumerate(d['jobs']):
            if j['result']!='accepted':
                a.scatter(i,d['errors_m'][i],marker='o',facecolor='white',edgecolor=col,lw=1.5,s=25,zorder=4)
        a.set(ylim=(-.6,15),yticks=[0,5,10,15],xlim=(-.4,31.4),xticks=[0,5,10,15,20,25,31],ylabel='Error (m)')
        a.text(.99,.94,n,transform=a.transAxes,ha='right',va='top',weight='bold',color=col)
    ax[-1].set_xlabel('Elapsed time (s)')
    save(fig,'ltc_position_errors')

def shift():
    j=load(W)['jobs'][2]['visual']
    v=j['extra_view']
    with rasterio.open(C/W/'ortho.tif') as src:
        a=src.read(1)
    u,y=v['origin_px']; x,z,n=v['crop_px']
    x0=min(u,x);y0=min(y,z);x1=max(u,x)+n;y1=max(y,z)+n
    fig,axs=plt.subplots(1,3,figsize=(9,3.05),layout='constrained')
    for ax,title,arr in zip(axs,['A   Anchor tile','B   Shifted tile','C   Map coverage'],[a[y:y+n,u:u+n],a[z:z+n,x:x+n],a[y0:y1,x0:x1]]):
        ax.imshow(arr,cmap='gray',vmin=0,vmax=255)
        ax.axis('off')
        ax.set_title(title,loc='left',fontsize=10,weight='bold')
    for i,(l,t,col) in enumerate([(u,y,'#00DFBF'),(x,z,'#FFAC38')]):
        axs[2].add_patch(Rectangle((l-x0+12,t-y0+12),n-24,n-24,edgecolor=col,facecolor='none',lw=2))
        axs[i].add_patch(Rectangle((12,12),n-24,n-24,edgecolor=col,facecolor='none',lw=2))
    save(fig,'ltc_shift_geometry')

def summer_diagnostic():
    d=load(SS)
    fig,ax=plt.subplots(figsize=(9,3.0),layout='constrained')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DEE6EB',lw=.7)
    ax.plot(range(12),[j['visual_error_m'] for j in d['jobs']],'s--',ms=5,color=colors[1],lw=1.6,label='Visual pose')
    ax.plot(range(12),d['errors_m'],'o-',ms=5,color=colors[0],lw=2,label='Navigation')
    ax.axhline(10,color='#556572',ls=':',lw=1.3,label='10 m threshold')
    ax.legend(loc='upper left',ncol=3,frameon=False)
    ax.set(xlim=(-.2,11.2),ylim=(0,60),xticks=list(range(12)),xlabel='Elapsed time (s)',ylabel='Horizontal error (m)')
    save(fig,'ltc_summer_suburb')

def matcher():
    src=get(C/'external_bench'/'external_matcher_summary_stage13_3.json')
    rows=[]
    for a in src['results']:
        raw=a['raw']
        assert not a['reused']
        flight = get(C/a['case']/'inputs.json')['camera']['frames']
        observed = get(C/'external_bench'/'visuals'/Path(a['visual_json']).name)['rows']
        assert [r['timestamp_us'] for r in observed] == [r['timestamp_us'] for r in flight]
        rows.append(dict(scene=a['case'],matcher=a['matcher'],queries=raw['n_frames'],fixes=raw['n_fix'],
                         raw_rmse_m=(raw['raw_stats'] or {}).get('rmse_m'),above_25m=raw['false_accepts_gt25m'],
                         visual_wall_s=raw['total_wall_s']))
    return rows

def score(case,method='proposed',n=None):
    d=load(case,method)
    jobs=d['jobs'][:n]
    e=d['errors_m'][:n]
    valid=np.array([v for v in e if v is not None])
    stats=dict(n=len(e),outputs=len(valid),within_10=int(sum(valid<=10)),pairs=sum(j['visual']['pairs_evaluated'] for j in jobs),
               crops=sum('crop_px' in j['visual']['extra_view'] for j in jobs),accepted=sum(j['result']=='accepted' for j in jobs),
               fallback=sum(j['visual']['search_mode']=='fallback_global' for j in jobs))
    if len(valid):
        stats.update(rmse=float(np.sqrt(np.mean(valid**2))),peak=float(max(valid)),p95=float(np.percentile(valid,95)))
    return stats

def calibration_summary():
    """Use the pre-fusion pose diagnostics saved by geofusion.run on full clips."""
    result = {}
    for case in sites:
        data = load(case)
        diag = data['calibration']
        n = sum((j['visual'].get('camera_pose') or {}).get('info_6x6') is not None for j in data['jobs'])
        assert diag and n == diag['n']
        hits = round(n * diag['coverage95'])
        assert abs(hits/n - diag['coverage95']) < 1e-9
        result[case] = dict(visual_poses=n, inside95=hits, coverage95=diag['coverage95'],
                            mean_d2=diag['mean_d2'], scale=data['config']['scale'])
    return result

def export_frames(arms):
    """Write every scored query once per arm. The two overlapping revisit
    windows can be recovered by taking the first 12 regional queries.
    """
    with (HERE / 'ltc_frames.csv').open('w', newline='', encoding='utf8') as f:
        out = csv.writer(f)
        out.writerow(['arm', 'clip', 'flight', 'query_index', 'frame', 'timestamp_us',
                      'elapsed_s', 'navigation_error_m', 'visual_error_m', 'update',
                      'search_mode', 'shifted_tile', 'pairs_evaluated',
                      'measured_visual_s', 'flow_velocity_accepted', 'imu_period_us'])
        periods = {}
        for arm in arms:
            cases = sites + ([FS, SW, SS] if arm == 'proposed' else [])
            for case in cases:
                d = load(case, arm)
                record = get(C / case / 'inputs.json')
                jobs = d['jobs']
                start = jobs[0]['visual']['timestamp_us']
                if case not in periods:
                    with (C / case / 'imu.csv').open() as stream:
                        ticks = np.array([int(r['timestamp']) for r in csv.DictReader(stream)])
                    dt = np.unique(np.diff(ticks[(ticks>=start) & (ticks<=jobs[-1]['visual']['timestamp_us'])]))
                    assert len(dt) == 1 and dt[0] > 0
                    periods[case] = int(dt[0])
                assert d['delay_s'] == 0 and d['provider'] == 'CPUExecutionProvider'
                assert len(jobs) == len(d['errors_m']) == len(record['camera']['frames'])
                for i, job in enumerate(jobs):
                    v = job['visual']
                    t = v['timestamp_us']
                    source = record['camera']['frames'][i]
                    assert (v['frame'], t) == (source['frame'], source['timestamp_us'])
                    out.writerow([arm, case, record['campaign'], i, v['frame'], t,
                                  (t-start)/1e6, d['errors_m'][i], job.get('visual_error_m'),
                                  job['result'], v['search_mode'], int('crop_px' in v['extra_view']),
                                  v['pairs_evaluated'], job['measured_s'],
                                  int(bool((v.get('flow') or {}).get('accepted'))), periods[case]])

if __name__=='__main__':
    summer_diagnostic()
    shift()
    regions()
    out={'iou':season_map(),'matchers':matcher(),'visual_calibration':calibration_summary()}
    out['regions']={c:score(c) for c in sites}
    out['seasons']={c:score(c,n=12) for c in seasons}
    out['ablation']={}
    for a in ['proposed','no_shift','no_joint','no_information','no_heading_priority']:
        out['ablation'][a]={c:score(c,a) for c in sites}
    export_frames(out['ablation'])
    (HERE/'ltc_evidence.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')
