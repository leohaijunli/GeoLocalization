"""Rebuild guide rate tables from the packaged evidence. Use --plot for the timeline."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def summarize(group, arm, clip, segments):
    rows = [q for s in segments for q in s]
    n = len(rows)
    ages, gaps, start, slots_s = [], [], [], 0.
    for segment in segments:
        times = [int(q['timestamp_us']) for q in segment]
        assert all(abs(b-a-1e6) < 1000 for a, b in zip(times, times[1:]))
        slots_s += len(times)*(times[-1]-times[0]) / (len(times)-1) / 1e6
        last = None
        for t, q in zip(times, segment):
            if q['update'] == 'accepted':
                if last is None:
                    start.append((t-times[0])/1e6)
                else:
                    gaps.append((t-last)/1e6)
                last = t
            if last is not None:
                ages.append((t-last)/1e6)
    valid = [float(r['navigation_error_m']) for r in rows if r['navigation_error_m']]
    absolute = sum(q['update']=='accepted' for q in rows)
    elapsed = sum(float(q['measured_visual_s']) for q in rows)
    periods = {int(r['imu_period_us']) for r in rows}
    assert len(periods)==1
    return dict(group=group, arm=arm, clip=clip, queries=n, imu_hz=1e6/periods.pop(),
                query_hz=n/slots_s, positions=len(valid), nav_equiv_hz=len(valid)/slots_s,
                absolute=absolute, absolute_equiv_hz=absolute/slots_s,
                partial=sum(r['update']=='partial' for r in rows),
                velocity=sum(int(r['flow_velocity_accepted']) for r in rows),
                max_start_s=max(start, default=None), max_abs_gap_s=max(gaps, default=None),
                max_age_s=max(ages, default=None), visual_service_s=elapsed,
                visual_queries_per_s=n/elapsed, nav_per_s_upper_bound=len(valid)/elapsed,
                rmse_m=math.sqrt(sum(e*e for e in valid)/len(valid)) if valid else None)


def plot_timing(data, regions, seasons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    styles = {'Accepted':'#087E78', 'Rejected':'#B54E30', 'No fix':'#CCD8E1',
              'Partial':'#775898', 'Velocity':'#D8941C', 'No output':'#38495B'}
    def label(r):
        if not r['navigation_error_m']:
            return 'No output'
        if int(r['flow_velocity_accepted']):
            return 'Velocity'
        return {'accepted':'Accepted', 'partial':'Partial', 'no_fix':'No fix',
                'rejected':'Rejected'}[r['update']]
    fig, axs = plt.subplots(2, 1, figsize=(9.2, 4.6), gridspec_kw={'height_ratios':[3,5]})
    for ax, clips, labels, ticks, title in [
        (axs[0], regions, ['Water · winter','Forest · winter','Suburb · autumn'],
         [0,5,10,15,20,25,31], 'A    Regional clips   /   32 queries'),
        (axs[1], seasons, ['Forest · winter','Forest · summer','Suburb · winter',
                           'Suburb · autumn','Suburb · summer'],
         list(range(12)), 'B    Seasonal revisits   /   12 queries')]:
        ax.set_title(title, loc='left', fontsize=11, weight='bold', color='#12394D',pad=8)
        for i, clip in enumerate(clips):
            rows = data['proposed',clip][:ticks[-1]+1]
            ax.barh([i]*len(rows),[.96]*len(rows),left=[j-.48 for j in range(len(rows))],
                    color=[styles[label(r)] for r in rows],height=.79)
        ax.set(xlim=(-.5,ticks[-1]+.5),ylim=(len(labels)-.5,-.5),xticks=ticks)
        ax.set_yticks(range(len(labels)),labels)
        ax.tick_params(length=0, labelsize=10, colors='#19394A')
        for side in ax.spines.values():
            side.set_visible(False)
    fig.legend(handles=[Patch(color=v,label=k) for k,v in styles.items()],loc='lower center',
               ncol=6,frameon=False,fontsize=9.5,handlelength=1,columnspacing=1.3)
    fig.subplots_adjust(left=.19,right=.99,top=.91,bottom=.15,hspace=.68)
    fig.savefig(HERE/'ltc_update_timeline.png',dpi=210,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


def calculate():
    info = json.loads((HERE/'ltc_evidence.json').read_bytes())
    data = defaultdict(list)
    with (HERE/'ltc_frames.csv').open(encoding='utf8',newline='') as f:
        for q in csv.DictReader(f):
            data[q['arm'],q['clip']].append(q)
    result = []
    for category in ('regions','seasons'):
        for clip, expected in info[category].items():
            r = summarize(category,'proposed',clip,[data['proposed',clip][:expected['n']]])
            assert r['absolute']==expected['accepted'] and r['positions']==expected['outputs']
            if category == 'regions':
                full = [float(q['navigation_error_m']) for q in data['proposed',clip]]
                base = [float(q['navigation_error_m']) for q in data['no_shift',clip]]
                differences = [b-a for a,b in zip(full,base,strict=True)]
                sq = sorted((b*b-a*a for a,b in zip(full,base,strict=True)),reverse=True)
                r.update(improved_ge_1m=sum(d >= 1 for d in differences),
                         worsened_ge_1m=sum(d <= -1 for d in differences),
                         top5_delta_sq_m2=sum(sq[:5]), total_delta_sq_m2=sum(sq))
            result.append(r)
    for arm, clips in info['ablation'].items():
        if arm != 'proposed':
            for clip in clips:
                result.append(summarize('ablation',arm,clip,[data[arm,clip]]))
        result.append(summarize('pooled',arm,'three_regions',[data[arm,c] for c in clips]))
    for m in info['matchers']:
        case = m['scene']
        q = next(r for r in result if r['clip']==case and r['arm']=='proposed')
        assert m['queries']==q['queries']
        result.append(dict(group='visual_only',arm=m['matcher'],clip=case,queries=m['queries'],
                           query_hz=q['query_hz'],visual_queries_per_s=m['queries']/m['visual_wall_s'],
                           raw_poses=m['fixes'],raw_pose_equiv_hz=q['query_hz']*m['fixes']/m['queries'],
                           raw_visual_wall_s=m['visual_wall_s']))
    if '--plot' in sys.argv:
        plot_timing(data,info['regions'],info['seasons'])
    return result


if __name__=='__main__':
    result = calculate()
    with (HERE/'ltc_rates.csv').open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,list(dict.fromkeys(k for r in result for k in r)))
        writer.writeheader()
        writer.writerows(result)
    print('Rate summaries:',len(result))
