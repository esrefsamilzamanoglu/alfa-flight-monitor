"""Decode trusted-archive tabular contents as inert proxy records, then build causal IMU bins.

No pandas objects or pickle-supplied modules/functions are imported or executed.
Python 3.12 / NumPy. Run in this folder after download.py. Requires the comparison
fingerprints from sibling arducrash/fingerprints.csv for the cross-set check.
"""
import csv, hashlib, io, json, pickle, re, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

SIX=('GyrX','GyrY','GyrZ','AccX','AccY','AccZ')
ATT=('DesRoll','Roll','DesPitch','Pitch','DesYaw','Yaw')
DT_US=100_000
MIN_STEPS=60
HASHES={'accz_hash':('IMU','AccZ'),'roll_hash':('ATT','Roll'),'gpslat_hash':('GPS','Lat')}
class Node:
    def __new__(cls,*args):
        obj=super().__new__(cls)
        obj.args=args
        obj.state=None
        return obj
    def __setstate__(self,state): self.state=state
    def __repr__(self):return f"<{self.tag}>"
import copyreg
copyreg.clear_extension_cache()
class Reader(pickle.Unpickler):
    classes={}
    def find_class(self,module,name):
        tag=module+'.'+name
        if tag not in self.classes:
            self.classes[tag]=type('Record',(Node,),dict(tag=tag))
        return self.classes[tag]
    def persistent_load(self,pid):raise ValueError("Persistent reference not allowed")
def frame(obj):
    if obj is None:return {}
    a,arrays,ls,_=obj.state['_mgr'].state
    out={}
    for arr,locs in zip(arrays,ls,strict=True):
        names=locs.args[1]['data'].state[-1]
        _,shape,dt,fortran,raw=arr.state
        fmt=dt.args[0]
        if fmt not in ('f8','f4','i8','i4','u8','u4'):continue
        assert len(shape)==2 and shape[0]==len(names)
        dtype=dt.state[1]+fmt
        if dtype[0] not in '<>=': raise ValueError("Unexpected byte order")
        v=np.frombuffer(raw,dtype=dtype).reshape(shape,order='F' if fortran else 'C')
        for col,row in zip(names,v,strict=True):out[col]=row
    return out

def timestamp(table):
    for key,scale in [('TimeUS',1),('TimeMS',1000)]:
        if key in table and np.all(np.isfinite(table[key])):
            return np.asarray(table[key],dtype=np.int64)*scale,key
    return None,None
def digest(v):
    if v is None or not len(v):return ''
    return hashlib.sha256(np.asarray(v,dtype='<f4').tobytes()).hexdigest()
def write(path,rows):
    if not rows:return
    keys=dict.fromkeys(k for row in rows for k in row)
    with open(path,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(keys));w.writeheader();w.writerows(rows)
def getmeta(data):
    row=dict(vehicle=str(data.get('vehicleType') or 'unknown'),frame=str(data.get('frame') or 'unknown'))
    par=data.get('param') or {}
    for p in ['SYSID_SW_MREV','ANGLE_MAX','RATE_RLL_P','RATE_PIT_P','ATC_RAT_RLL_P','ATC_RAT_PIT_P','INS_GYRO_FILTER','FRAME_CLASS','FRAME_TYPE']:
        x=par.get(p)
        if isinstance(x,(int,float)) and np.isfinite(x): row[p]=x
    return row

def event_names(data,flight,raw_events):
    found=set()
    for k,cols in [('EV',('Id',)),('ERR',('Subsys','ECode'))]:
        table=data[k]
        if not all(c in table for c in cols): continue
        ts,_=timestamp(table)
        for i,vals in enumerate(zip(*(table[c] for c in cols))):
            if not np.isfinite(vals).all():continue
            name=k+'_'+'_'.join(str(int(v)) for v in vals)
            found.add(name)
            raw_events.append(dict(flight=flight,name=name,time_us=int(ts[i]) if ts is not None else ''))
    return found
def align_att(att,t):
    out=np.full((len(t),6),np.nan,dtype=np.float32)
    age=np.full(len(t),-1,dtype=np.int32)
    ta,_=timestamp(att)
    if ta is not None and len(ta) and np.all(np.diff(ta)>=0) and all(k in att for k in ATT):
        pos=np.searchsorted(ta,t,side='right')-1
        delta=t-ta[np.maximum(pos,0)]
        keep=(pos>=0)&(delta>=0)&(delta<=500_000)
        out[keep]=np.stack([att[k][pos[keep]] for k in ATT],axis=1)
        age[keep]=delta[keep]
    return out,age
def bins(t,x):
    # Intervals are (end-100ms,end]. Drop partial first and last intervals.
    first=((int(t[0])+DT_US-1)//DT_US)*DT_US
    idx=(t-first-1)//DT_US
    good=(idx>=0)&(idx<((int(t[-1])-first)//DT_US))
    idx=idx[good]
    if len(idx)==0:return
    cuts=np.r_[0,np.flatnonzero(np.diff(idx))+1]
    ct=np.diff(np.r_[cuts,len(idx)])
    b=np.add.reduceat(x[good],cuts,axis=0)/ct[:,None]
    right=first+(idx[cuts]+1)*DT_US
    sz=np.r_[0,np.flatnonzero(np.diff(right)!=DT_US)+1,len(right)]
    for a,e in zip(sz,sz[1:]):
        if e-a>=MIN_STEPS:
            yield right[a:e],np.ascontiguousarray(b[a:e],dtype='<f4'),ct[a:e].astype(np.int32)
def text_record(buf):
    names={}; columns={k:defaultdict(list) for k in ('GPS','IMU','ATT','ERR','EV')}
    for line in buf.decode('ascii',errors='replace').splitlines():
        tokens=[w.strip() for w in line.split(',')]
        if len(tokens)>5 and tokens[0]=='FMT' and tokens[3] in columns:names[tokens[3]]=tokens[5:]
        if tokens[0] not in names or len(tokens)-1!=len(names[tokens[0]]):continue
        try: vals=list(map(float,tokens[1:]))
        except ValueError:continue
        for name,v in zip(names[tokens[0]],vals):columns[tokens[0]][name].append(v)
    return {k:{field:np.array(x) for field,x in table.items()} for k,table in columns.items()}
def crash_clips():
    """Nonflat 64-observation clips at three interior locations per ArduCrash trace."""
    import tarfile
    clips=[]
    with tarfile.open('../../feasibility/ArduCrash.tar.gz') as tf:
        for member in tf.getmembers():
            if not member.isfile():continue
            data=Reader(io.BytesIO(tf.extractfile(member).read())).load()
            ident=member.name.rsplit('/',1)[-1]
            for table,col in [('IMU','AccZ'),('ATT','Roll')]:
                if table not in data:continue
                v=np.asarray(frame(data[table])[col],dtype='<f4')
                for pos in [.25,.5,.75]:
                    i=int(len(v)*pos)
                    clip=v[i:i+64]
                    if len(clip)==64 and len(np.unique(clip))>16:
                        clips.append((ident,table,col,clip.tobytes()))
    return clips

def process(z,files,base,evt_path,debug=False):
    clips=crash_clips()
    lookup=defaultdict(set)
    with open('../arducrash/fingerprints.csv') as f:
        for ref in csv.DictReader(f):
            for key in HASHES:
                if ref[key]: lookup[key,ref[key]].add(ref['id'])
    with open(evt_path) as f: flags={r['']:r for r in csv.DictReader(f)}
    inv=[]; manifest=[]; raw_events=[]; err=[]; cross=[]
    seen={}; seqs={}; totals=Counter(); fields=Counter()
    if not debug: (base/'imu').mkdir(exist_ok=True,parents=True)
    for count,k in enumerate(files):
        if count%100==0: print('read',count,'records',len(manifest),'segments',flush=True)
        name=k.split('/')[-1].removesuffix('.log')
        assert re.fullmatch(r'flight\d+',name)
        row={'flight':name,'status':'checked'}
        inv.append(row)
        try:
            buf=z.read(k)
            row['raw_hash']=hashlib.sha256(buf).hexdigest()
            if k.endswith('.log'):
                tables=text_record(buf)
                row.update(vehicle='ArduCopter',frame='unknown',encoding='text')
            else:
                data=Reader(io.BytesIO(buf)).load()
                row.update(getmeta(data),encoding='pickle')
                tables={key:frame(data.get(key)) for key in ('GPS','IMU','ATT','ERR','EV')}
            imu=tables['IMU']; att=tables['ATT']
            fields[','.join(imu)]+=1
            for key,(source,col) in HASHES.items():
                h=digest(tables[source].get(col))
                row[key]=h
                if h and (key,h) in lookup:
                    for fileid in sorted(lookup[key,h]):cross.append(dict(flight=name,crash=fileid,matched=key))
            matched={m['crash'] for m in cross if m['flight']==name}
            raw_sig={(table,col):np.asarray(tables[table][col],dtype='<f4').tobytes() for table,col in [('IMU','AccZ'),('ATT','Roll')] if col in tables[table]}
            for ident,table,col,clip in clips:
                if ident not in matched and clip in raw_sig.get((table,col),b''):
                    matched.add(ident)
                    cross.append(dict(flight=name,crash=ident,matched='64sample_'+col))
            indicators=event_names(tables,name,raw_events)
            label=flags[name]
            mistakes=[k for k,v in label.items() if k and (int(k in indicators)!=int(v))]
            row.update(event_disagreements=len(mistakes),mismatch_names=';'.join(mistakes))
            for bad in mistakes:totals[bad]+=1
            if matched:
                row['status']='cross_match'
                continue
            if not imu: row['status']='no_imu';continue
            if not all(k in imu for k in SIX): row['status']='incomplete_columns';continue
            ts,time_key=timestamp(imu)
            if ts is None: row['status']='no_imu_time';continue
            if not len(ts):row['status']='empty_imu';continue
            x=np.stack([imu[k] for k in SIX],axis=1)
            row.update(rows=len(ts),time_key=time_key,att_time_key=timestamp(att)[1])
            good=np.isfinite(x).all(axis=1)
            row['invalid_rows']=int((~good).sum())
            ts,x=ts[good],x[good]
            if len(ts)<2:row['status']='too_short';continue
            dt=np.diff(ts)
            row.update(max_gap_us=int(dt.max()),gaps_gt_200ms=int((dt>200_000).sum()),
                       noninc=int((dt<=0).sum()),duration_s=(ts[-1]-ts[0])/1e6)
            if (dt<0).any(): row['status']='clock_reset';continue
            keep=np.r_[dt>0,True] # Retain the final observation on equal timestamps.
            ts,x=ts[keep],x[keep]
            if len(ts)<2:row['status']='too_short';continue
            rate=float(1e6/np.median(np.diff(ts)))
            row.update(median_hz=round(rate,3),median_accz=round(float(np.median(x[:,5])),4),
                       median_acc_norm=round(float(np.median(np.linalg.norm(x[:,3:],axis=1))),4))
            if rate<9.0: row['status']='rate_lt_9'; continue
            if np.any(np.ptp(x,axis=0)==0):row['status']='flat_channel'; continue
            h=digest(x)
            row['six_hash']=h
            if h in seen: row['status']='duplicate_six';row['duplicate_of']=seen[h];continue
            seen[h]=name
            steps=segments=att_ok=0
            for i,(t,b,n) in enumerate(bins(ts,x)):
                if not np.isfinite(b).all():raise ValueError("Invalid bin")
                sig=digest(b)
                if sig in seqs: continue
                seqs[sig]=name
                tail,age=align_att(att,t)
                filename=f'imu/{name}_{i:03d}.npz'
                if not debug:np.savez(base/filename,x=b,t_us=t,n_raw=n,att_deg=tail,att_age_us=age)
                natt=int(np.isfinite(tail).all(axis=1).sum())
                manifest.append(dict(flight=name,file=filename,n=len(t),start_us=int(t[0]),end_us=int(t[-1]),att_valid=natt,
                                   frame=row['frame'],vehicle=row['vehicle'],sha256_x=sig))
                steps+=len(t);segments+=1;att_ok+=natt
            row.update(steps=steps,segments=segments,att_steps=att_ok)
            row['status']='included' if steps else 'no_6s_segment'
        except Exception as e:
            row['status']='error'
            err.append([name,str(e)[:130]])
            if len(err)<5:print(name,repr(e)[:120])
    s=dict(records=len(inv),status=Counter(r['status'] for r in inv),vehicles=Counter(r.get('vehicle') for r in inv),
           frame=Counter(r.get('frame') for r in inv if r['status']=='included'),
           time_keys=Counter(r['time_key'] for r in inv if r['status']=='included'),
           total_10Hz=sum(m['n'] for m in manifest),segments=len(manifest),
           windows_60_stride_1=sum(m['n']-59 for m in manifest),
           windows_60_stride_60=sum(m['n']//60 for m in manifest),
           att_valid=sum(m['att_valid'] for m in manifest),
           event_agree_exact=sum(r.get('event_disagreements')==0 for r in inv),
           event_disagreements=sum(totals.values()),event_mismatch=dict(totals),raw_events=len(raw_events),
           raw_events_time=sum(r['time_us']!='' for r in raw_events),cross_match=cross,
           errors=err[:16],imu_schemas=fields)
    print(json.dumps(s,indent=1),flush=True)
    if not debug:
        (base/'summary.json').write_text(json.dumps(s,indent=2))
        write(base/'manifest.csv',manifest)
        write(base/'flights.csv',inv)
        write(base/'events.csv',raw_events)
        if len(err):write(base/'errors.csv',[dict(flight=a,issue=b) for a,b in err])
        if cross:write(base/'cross_matches.csv',cross)
    return s
if __name__=='__main__':
    base=Path('.')
    from download import verify,goal
    verify(base/"ArduLogs.zip",goal)
    verify(base/"ArduEvents.csv","449db35c3090a6d6a97a88ce8447583a")
    with zipfile.ZipFile(base/'ArduLogs.zip') as z:
        names=sorted(f for f in z.namelist() if not f.endswith('/'))
        assert len(names)==1104
        result=process(z,names,base,'ArduEvents.csv')
