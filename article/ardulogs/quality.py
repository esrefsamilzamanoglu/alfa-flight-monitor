"""Assess non-overlapping 5 s IMU windows by log without altering the source NPZ archive."""
from decode import *
m=list(csv.DictReader(open('manifest.csv')))
out=[]; dropped=0; total=Counter(); kept=Counter(); partial=0; tailbad=0
for v in m:
    with np.load(v["file"]) as d:
        x=d['x'].astype('float64')
        g=np.max(np.abs(x[:,:3]),axis=1)
        a=np.max(np.abs(x[:,3:]),axis=1)
        bad=(g>50)|(a>200)
        if bad.any():
            out.append({**v,'gyro_peak':g.max(),'acc_peak':a.max(),'n_bad':int(bad.sum())})
        ns=len(x)//50
        partial+=len(x)%50
        tailbad+=int(bad[ns*50:].sum())
        mask=bad[:ns*50].reshape(ns,50).any(axis=1)
        dropped+=int(mask.sum())
        total[v['flight']]+=ns
        kept[v['flight']]+=ns-int(mask.sum())
write('invalid_segments.csv',out)
write('windows_by_flight.csv',[dict(flight=k,windows=total[k],kept=kept[k]) for k in total])
report=dict(steps=sum(int(v['n']) for v in m),partial_samples=partial,invalid_in_partial=tailbad,
            bad_samples=sum(int(v['n_bad']) for v in out),total_complete=sum(total.values()),rejected=dropped,
            kept=sum(kept.values()),kept_flights=sum(int(v>0) for v in kept.values()),
            kept_hours=sum(kept.values())*5/3600)
Path('windows_qc.json').write_text(json.dumps(report,indent=2))
print(report)
