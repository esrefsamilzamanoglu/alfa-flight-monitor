"""Read back every 10 Hz segment and independently check manifest and metadata."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
from collections import Counter,defaultdict
def rows(s):
    with open(s,encoding='utf-8') as f:
        return list(csv.DictReader(f))
def trange(xs):
    return [round(float(q),5) for q in np.quantile(xs,[0,.01,.25,.5,.75,.99,1])]
s=json.loads(Path('summary.json').read_text())
finfo={r['flight']:r for r in rows('flights.csv')}
assert len(finfo)==1104 and not s['errors']
cross=rows('cross_matches.csv')
assert all(finfo[r['flight']]['status']=='cross_match' for r in cross)
eligible={k for k,v in finfo.items() if v['status']=='included'}
all_segments=rows('manifest.csv')
assert {r['flight'] for r in all_segments}==eligible
assert not eligible & {r['flight'] for r in cross}
sig=set()
total=0;maxgyro=[];maxacc=[];sizes=[]; unique=set()
duration=Counter()
for r in all_segments:
    n=int(r['n'])
    with np.load(r['file'],allow_pickle=False) as z:
        x=z['x'];t=z['t_us'];age=z['att_age_us'];counts=z['n_raw']
    assert x.shape==(n,6) and x.dtype==np.float32 and np.isfinite(x).all()
    assert t[0]==int(r['start_us']) and t[-1]==int(r['end_us'])
    assert n>=60 and np.all(np.diff(t)==100000) and not np.any(t%100000)
    assert counts.min()>=1 and age.min()>=-1 and age.max()<=500000
    h=hashlib.sha256(x.astype('<f4').tobytes()).hexdigest()
    assert h==r['sha256_x'] and h not in sig
    sig.add(h)
    maxgyro.append(np.abs(x[:,:3]).max())
    maxacc.append(np.abs(x[:,3:]).max())
    sizes.append(n)
    duration[r['flight']]+=n
    total+=n
assert total==s['total_10Hz']
assert all(duration[k]==int(finfo[k]['steps']) for k in eligible)
hashes={finfo[k]['six_hash'] for k in eligible}
assert len(hashes)==len(eligible)
events=rows('events.csv')
meta={r['']:r for r in rows('ArduEvents.csv')}
assert set(meta)==set(finfo)
flags=defaultdict(set)
for e in events: flags[e['flight']].add(e['name'])
indicators=[k for k in next(iter(meta.values())) if k]
errors=[(k,field) for k in meta for field in indicators if int(meta[k][field])!=int(field in flags[k])]
assert len(errors)==s['event_disagreements']
result=dict(steps=total,segments=len(sig),eligible=len(eligible),hours=round(total/36000,4),
           matched_cases=len({r['crash'] for r in cross}),matched_logs=len({r['flight'] for r in cross}),
           raw_events=len(events),event_flag_mismatches=len(errors),
           quantiles=[0,.01,.25,.5,.75,.99,1],
           quantile_segment_n=trange(sizes),quantile_max_gyro_rad_s=trange(maxgyro),quantile_max_acc_m_s2=trange(maxacc),
           quantile_median_az=trange([float(finfo[k]['median_accz']) for k in eligible]),
           quantile_median_acc_norm=trange([float(finfo[k]['median_acc_norm']) for k in eligible]),
           quantile_median_hz=trange([float(finfo[k]['median_hz']) for k in eligible]))
for path in ('ArduLogs.zip','ArduEvents.csv','manifest.csv','flights.csv'):
    with open(path,'rb') as f: result[path+'_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
Path('audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=1))
