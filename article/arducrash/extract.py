"""Read the exact Figshare ArduCrash v2 archive into passive records and 10 Hz sequences.
Usage: python extract.py [optional path to ArduCrash.tar.gz]
Only Python and NumPy are needed. No third-party class is imported from the archive.
"""
import bisect
import csv
import hashlib
import io
import json
from pathlib import Path
import pickle
import pickletools
import sys
import tarfile
import numpy as np

BASE = Path(__file__).resolve().parent
SRC = BASE.parent.parent / 'feasibility' / 'ArduCrash.tar.gz'
EXPECTED = 'd761ef8b47ac51d6f4224e17d6a59a776c65235cc25af9ab3b92732c080f38ec'
COLUMNS = ('GyrX','GyrY','GyrZ','AccX','AccY','AccZ')
ALLOWED = {
    'numpy.ndarray','numpy.dtype','numpy.core.multiarray._reconstruct',
    'pandas.core.frame.DataFrame','pandas.core.indexes.base.Index',
    'builtins.slice','pandas.core.indexes.numeric.Int64Index',
    'pandas.core.indexes.base._new_Index','pandas.core.internals.managers.BlockManager',
}
CATEGORIES = {'1':'inflight_control_loss','2':'takeoff_or_cruise','3':'equipment'}

class Record:
    def __new__(cls,*args):
        o=super().__new__(cls)
        o.args=args
        return o
    def __setstate__(self,state):
        self.state=state

class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        qualname=module+'.'+name
        if qualname not in ALLOWED:
            raise ValueError(qualname)
        return type(qualname,(Record,),{})

def read(raw):
    for op,_,_ in pickletools.genops(raw):
        if op.name in ('EXT1','EXT2','EXT4','PERSID','BINPERSID'):
            raise ValueError(op.name)
    return Reader(io.BytesIO(raw)).load()

def array(a):
    _,shape,kind,isfortran,payload=a.state
    name=kind.args[0]
    if name=='O8':
        assert isinstance(payload,list) and all(isinstance(v,str) for v in payload)
        return payload
    assert name in ('i8','f8','i4','f4','u4','u8') and kind.state[1]=='<'
    assert len(shape)==1 or (len(shape)==2 and shape[0]==1)
    seq=np.frombuffer(payload,dtype='<'+name)
    assert len(seq)==shape[-1]
    return seq

def table(data,name):
    if name not in data:return {}
    mgr=data[name].state['_mgr'].state
    keys=array(mgr[0][0].args[1]['data'])
    ix=array(mgr[0][1].args[1]['data'])
    cols={}
    for block in mgr[3]['0.14.1']['blocks']:
        lo,hi,step=block['mgr_locs'].args
        assert hi==lo+1 and step==1
        cols[keys[lo]]=array(block['values'])
    assert len(cols)==len(keys) and all(len(v)==len(ix) for v in cols.values())
    cols['index']=ix
    return cols

def times_us(table):
    return table['TimeUS'] if 'TimeUS' in table else table['TimeMS']*1000

def fingerprint(v):
    return hashlib.sha256(np.asarray(v,dtype='<f4').tobytes()).hexdigest() if v is not None else ''

def export_csv(file,rows):
    with (BASE/file).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def extract(name,raw):
    d=read(raw)
    imu=table(d,'IMU')
    att=table(d,'ATT')
    err=table(d,'ERR')
    gps=table(d,'GPS')
    mask=(err['Subsys']==12)&(err['ECode']==1)
    assert mask.sum()==1
    anchor_idx=int(err['index'][mask][0])
    anchor_t=int(err['TimeUS'][mask][0]) if 'TimeUS' in err else None
    hashes=dict(id=name,accz_hash=fingerprint(imu.get('AccZ')),roll_hash=fingerprint(att['Roll']),gpslat_hash=fingerprint(gps['Lat']))
    row=dict(**hashes,sha256=hashlib.sha256(raw).hexdigest(),category=CATEGORIES[name.split('_')[1]],
             att_rows=len(att['Roll']),imu_rows=len(imu.get('AccZ',())),crashcheck_line=anchor_idx,
             crashcheck_s=anchor_t/1e6 if anchor_t is not None else None,
             frame=next((str(v).split()[-1] for v in d['MSG'].values() if str(v).startswith('Frame:')),'unknown'))
    ev=[]
    for i,k in enumerate(err['index']):
        e=dict(id=name,record_index=int(k),subsys=int(err['Subsys'][i]),ecode=int(err['ECode'][i]))
        if 'TimeUS' in err:
            e['time_s']=err['TimeUS'][i]/1e6
            e['source']='ERR.TimeUS'
        elif imu:
            q=bisect.bisect_left(imu['index'],k)
            e['previous_imu_s']=times_us(imu)[q-1]/1e6 if q else None
            e['next_imu_s']=times_us(imu)[q]/1e6 if q<len(imu['index']) else None
            e['source']='order_only'
        else:
            e['source']='index_only'
        ev.append(e)
    if not imu:
        row.update(status='excluded_no_IMU',n=0)
        return row,ev,hashes,[]
    us=times_us(imu).astype(np.int64)
    assert np.all(np.diff(imu['index'])>0) and np.all(np.diff(us)>0)
    assert imu['index'][-1]<anchor_idx and (anchor_t is None or us[-1]<anchor_t)
    raw_x=np.column_stack([imu[k] for k in COLUMNS])
    assert np.isfinite(raw_x).all()
    # Restrict to the final continuous run, do not join different segments or interpolate across holes.
    gaps=np.flatnonzero(np.diff(us)>100000)
    gap_records=[dict(id=name,last_s=us[i]/1e6,resume_s=us[i+1]/1e6,gap_s=(us[i+1]-us[i])/1e6) for i in gaps]
    first=int(gaps[-1]+1) if len(gaps) else 0
    times=us[first:]
    vals=raw_x[first:]
    # Trailing bins on a boot-time 100-ms grid. The final incomplete bin is excluded.
    grid=np.arange(((times[0]+99999)//100000+1)*100000,times[-1]+1,100000,dtype=np.int64)
    lo=np.searchsorted(times,grid-100000,side='right')
    hi=np.searchsorted(times,grid,side='right')
    n=hi-lo
    assert np.all(n>=2)
    sums=np.vstack((np.zeros((1,6)),np.cumsum(vals,axis=0,dtype=np.float64)))
    x=((sums[hi]-sums[lo])/n[:,None]).astype('<f4')
    assert x.shape==(len(grid),6) and np.isfinite(x).all()
    features=dict(t=grid/1e6,x=x)
    if 'TimeUS' in att:
        # Most recent attitude only. Missing/old values stay NaN and never enter x.
        k=np.searchsorted(att['TimeUS'],grid,side='right')-1
        age=grid-att['TimeUS'][np.maximum(k,0)]
        ok=(k>=0)&(age<=200000)
        assert np.all(np.diff(att['TimeUS'])>0)
        for var,cols in [('cmd',('DesRoll','DesPitch','DesYaw')),('meas',('Roll','Pitch','Yaw'))]:
            array=np.full((len(grid),3),np.nan,dtype='<f4')
            array[ok]=np.column_stack([att[col] for col in cols])[k[ok]]
            features[var]=array
        features['att_valid']=ok
        row['att_valid_count']=int(ok.sum())
    np.savez_compressed(BASE/'npz'/(name+'.npz'),**features)
    row.update(status='included',clock='TimeUS' if 'TimeUS' in imu else 'TimeMS',
               n=len(grid),duration_s=len(grid)/10,selected_raw_rows=len(times),gaps=len(gaps),
               source_start_s=us[0]/1e6,source_end_s=us[-1]/1e6,start_s=grid[0]/1e6,end_s=grid[-1]/1e6,
               raw_period_median_ms=float(np.median(np.diff(us)))/1000,
               selected_max_gap_ms=float(np.max(np.diff(times)))/1000,
               bin_min=int(n.min()),bin_max=int(n.max()),median_accZ=float(np.median(x[:,5])),
               output_sha256=hashlib.sha256(x.tobytes()).hexdigest())
    return row,ev,hashes,gap_records

def main(src):
    if hashlib.sha256(src.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError('Archive differs from the verified Figshare v2')
    (BASE/'npz').mkdir(exist_ok=True)
    manifest=[];events=[];hashes=[];gaps=[]
    with tarfile.open(src,'r:gz') as a:
        for item in sorted((f for f in a if f.isfile()),key=lambda x:x.name):
            row,e,h,g=extract(Path(item.name).name,a.extractfile(item).read())
            manifest.append(row);events.extend(e);hashes.append(h);gaps.extend(g)
    assert len(manifest)==len({r['roll_hash']for r in manifest})==8
    assert len({r['accz_hash']for r in manifest if r['accz_hash']})==7
    export_csv('manifest.csv',manifest)
    export_csv('events.csv',events)
    export_csv('fingerprints.csv',hashes)
    export_csv('gaps.csv',gaps)
    summary=dict(logs=len(manifest),usable=sum(r['n']>0 for r in manifest),samples=sum(r['n'] for r in manifest),
                 total_raw_imu=sum(r['imu_rows'] for r in manifest),exact_crashcheck_times=sum(r['crashcheck_s'] is not None for r in manifest),
                 gap_count=len(gaps),n_with_command_pairs=sum('att_valid_count' in r for r in manifest))
    print(summary)
    (BASE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else SRC)
