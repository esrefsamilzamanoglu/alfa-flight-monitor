"""Independent validation for saved tensors, ALFA clock overlap and pilot rows."""
from build_alfa import HERE, ARC, IMU, FRD, PILOT, DATA, SEC, load
from itertools import combinations
from collections import Counter
import numpy as np
import csv,json,hashlib,zipfile
def table(f):
    with f.open(encoding='utf-8') as fp:
        return list(csv.DictReader(fp))
def run():
    pilot=table(PILOT/'decision_grid.csv')
    manifest=table(HERE/'manifest.csv')
    assert len(list(DATA.glob('*.npz')))==len(manifest)==46
    counts=Counter()
    source={}
    hashes={}
    with zipfile.ZipFile(ARC) as z:
        for row in manifest:
            sequence=row['sequence']
            path=HERE/row['file']
            hashes[row['file']]=hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path,allow_pickle=False) as a:
                assert all(a[k].dtype.kind!='O' for k in a.files)
                t=a['t'];n=len(t);x=a['x'];ctx=a['ctx'];age=a['age_s']
                assert np.array_equal(t,np.arange(n)/10)
                assert x.shape==(n,6) and x.dtype==np.float32 and ctx.shape==(n,11) and ctx.dtype==np.float32
                assert np.isfinite(x).all() and np.all(np.isfinite(ctx).all(1)==a['ctx_valid'])
                assert np.all(np.isfinite(ctx[(t>=0.4)&(t<t[-1])]))
                assert np.all((age[a['channel_valid']]>=0))
                assert np.all(age[a['channel_valid']]<=0.8)
                idx=np.where(a['pilot_row']>=0)[0]
                for j,k in zip(idx,a['pilot_row'][idx]):
                    r=pilot[k]
                    assert r['sequence']==sequence and t[j]==int(r['second']) and a['y'][j]==int(r['y'])
                counts['pilot_matches']+=len(idx)
                counts['ctx_invalid_past_0.4s']+=int(np.sum(~a['ctx_valid'][t>=0.4]))
                counts['pilot_windows_missing_2s_ctx']+=sum(not a['ctx_valid'][j-19:j+1].all() for j in idx)
                stem='processed/carbonZ_'+sequence+'/carbonZ_'+sequence+'-mavros-'
                ts,v=load(z,stem+'imu-data_raw.csv',IMU,'base_link')
                source[sequence]=(set(ts),set(tuple(r) for r in v),set((v[i:i+3]).tobytes() for i in range(len(v)-2)))
                obs=(np.rint(t*SEC).astype('int64')+int(ts[0]))
                ids=np.searchsorted(ts,obs,side='right')-1
                assert np.all((obs-ts[ids])>=0) and np.all(obs<=ts[-1])
                assert np.array_equal(x,(v[ids]*FRD).astype('float32'))
                counts['x_rows_checked']+=n
    for a,b in combinations(sorted(source),2):
        for k,axis in enumerate(('timestamp','6D','6D_triplet')):
            overlap=len(source[a][k]&source[b][k])
            counts['shared_'+axis]+=overlap
            if a[:10]!=b[:10]:counts['cross_day_shared_'+axis]+=overlap
            if k==2 and overlap>0:print(a,b,'triplets',overlap)
    res={k:int(v) for k,v in counts.items()}
    (HERE/'verification.json').write_text(json.dumps(res,indent=2)+'\n')
    (HERE/'array_hashes.sha256').write_text(''.join(h+'  '+p+'\n' for p,h in hashes.items()))
    print(res)
if __name__=='__main__':run()
