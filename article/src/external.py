"""All disjoint complete five-second blocks, never crossing a recording gap."""
from pathlib import Path
import csv, numpy as np, json
from collections import defaultdict
rng=np.random.default_rng(922)
groups=defaultdict(list)
for r in csv.DictReader(open('ardulogs/manifest.csv',encoding='utf-8-sig')):
    p=Path('ardulogs')/r['file']
    groups[r['flight']].append(p)
sets=[]
for flight,parts in sorted(groups.items()):
    sets.append(('L',flight,parts))
for p in sorted(Path('arducrash/npz').glob('*.npz')):
    sets.append(('C',p.stem,[p]))
assert len(sets)>8
out=[];x=[];origin=[];reject=[]
for kind,flight,parts in sets:
    arr=[np.load(p,allow_pickle=False)['x'] for p in parts]
    slices=[(j,i) for j,w in enumerate(arr) for i in range(0,len(w)-49,50)]
    if not slices:continue
    for b in range(len(slices)):
        j,i=slices[b]
        raw=arr[j][i:i+50].astype('float32').copy()
        assert raw.shape==(50,6) and np.isfinite(raw).all()
        if (np.abs(raw[:,:3])>50).any() or (np.abs(raw[:,3:])>200).any():
            reject.append(dict(kind=kind,flight=flight,file=str(parts[j]),start_10Hz=i))
            continue
        raw[:,3:]/=9.80665;raw[:,5]+=1
        x.append(raw);origin.append(kind)
        out.append(dict(kind=kind,flight=flight,file=str(parts[j]),start_10Hz=i))
with open('input/ext_index.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
Path('input/rejected.json').write_text(json.dumps(reject,indent=2))
print('rejected',len(reject))
np.savez_compressed('input/external.npz',x=np.array(x),kind=origin)
for k in ('L','C'):
    print(k,len(set(d['flight'] for d in out if d['kind']==k)),origin.count(k))
