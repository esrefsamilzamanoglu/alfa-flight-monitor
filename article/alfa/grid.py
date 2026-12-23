"""ALFA pilot: strictly trailing telemetry. Offline labels never enter predictors."""
from pathlib import Path
import hashlib, zipfile, json
import pandas as pd
import numpy as np

sensors = {"imu-data_raw":[f'field.{k}.{ax}' for k in ('angular_velocity','linear_acceleration') for ax in 'xyz'],
           "vfr_hud":["field.groundspeed","field.climb"]}
features = [k.removeprefix("field.")+"_"+metric for keys in sensors.values() for k in keys for metric in ['mean','std','delta']]
def read(z,f,keys):
    df=pd.read_csv(z.open(f),usecols=['%time']+keys).sort_values('%time')
    return df['%time'].to_numpy(dtype='int64'),df[keys].to_numpy(dtype=float)
def build():
    path=Path(__file__).resolve().parents[2]/'feasibility/processed.zip'
    h=hashlib.md5()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    if h.hexdigest()!='792c36aef2fd1fd19a91a53e3b3dcfdf': raise RuntimeError("ALFA file mismatch")
    rows=[]; manifest=[]; sec=10**9
    with zipfile.ZipFile(path) as z:
        filenames=z.namelist()
        suffix='-mavros-imu-data_raw.csv'
        for f in sorted(k for k in filenames if k.endswith(suffix)):
            stub=f[:-len(suffix)]
            seq=stub.split('/')[-1].removeprefix("carbonZ_")
            if 'no_ground_truth' in seq:continue
            spans=[]
            for k in filenames:
                if k.startswith(stub+'-failure_status-') and k.endswith('.csv'):
                    ts,y=read(z,k,['field.data'])
                    assert (y>0).all() and np.diff(ts).max()<0.6*sec
                    spans.append((ts[0],ts[-1]))
            assert bool(spans)==('no_failure' not in seq),seq
            channels=[read(z,stub+'-mavros-'+name+'.csv',keys) for name,keys in sensors.items()]
            start=channels[0][0][0]
            end=channels[0][0][-1]
            first=min((a for a,b in spans),default=end+2*sec)
            use=pos=0
            for t in range(start+2*sec,end+1,sec):
                label=int(any(lo<=t<=hi for lo,hi in spans))
                if not label and t>=first-200_000_000:continue
                x=[]
                for (tt,data),minimum in zip(channels,(12,3)):
                    lo,hi=np.searchsorted(tt,[t-2*sec,t],side="right")
                    v=data[lo:hi]
                    if len(v)<minimum or t-tt[hi-1]>0.8*sec:break
                    x.extend(np.column_stack([v.mean(0),v.std(0),v[-1]-v[0]]).ravel())
                if len(x)!=len(features) or not np.isfinite(x).all():continue
                rows.append([seq,seq[:10],int((t-start)//sec),label]+x)
                use+=1;pos+=label
            manifest.append([seq,seq[:10],(first-start)/1e9 if spans else None,use,pos])
    df=pd.DataFrame(rows,columns=['sequence','day','second','y']+features)
    assert len(manifest)==46 and df.sequence.nunique()==46 and df.day.nunique()==5
    assert all(n>0 for _,_,onset,_,n in manifest if onset is not None)
    print(df.groupby("day").agg(windows=('y','size'),positive=('y','sum'),sequences=('sequence','nunique')))
    keys=['sequence','day','second','y']
    grid=Path(__file__).resolve().with_name('decision_grid.csv')
    if grid.exists():
        pd.testing.assert_frame_equal(df[keys],pd.read_csv(grid).set_index('row').rename_axis(None))
        print("Verified all 4,625 decision-grid rows.")
    else:
        df[keys].to_csv(grid,index_label='row')
if __name__=='__main__':build()
