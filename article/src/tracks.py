"""Rebuild the relative 10 Hz flight tracks. The track is drawn from ROS local positions and never used as a predictor."""
from pathlib import Path
import numpy as np, pandas as pd,json,zipfile,io,sys
p=Path(__file__).resolve().parent.parent
cache=p/'input/izler.json'
if not cache.exists():
 tracks={}
 with zipfile.ZipFile(p.parent/'feasibility/processed.zip') as z:
    for r in pd.read_csv(p/'alfa/manifest.csv').itertuples():
        name='carbonZ_'+r.sequence
        df=pd.read_csv(z.open(f'processed/{name}/{name}-mavros-local_position-pose.csv'),usecols=['%time','field.pose.position.x','field.pose.position.y'])
        t=(df['%time']-int(r.start_ns)).to_numpy()*1e-9
        xy=df[['field.pose.position.x','field.pose.position.y']].to_numpy(copy=True)
        xy-=xy[0].copy()
        assert np.all(np.diff(t)>0) and np.isfinite(xy).all()
        tt=np.arange(0,r.duration_s+.005,.1)
        tracks[r.sequence]=np.column_stack([np.interp(tt,t,x) for x in xy.T]).round(2).tolist()
 cache.write_text(json.dumps(tracks,separators=(',',':')))
