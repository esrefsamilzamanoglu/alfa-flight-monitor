"""Validate the exported sequences independently and derive detector-relative traces."""
from pathlib import Path
import numpy as np
import csv
import tarfile
import extract as ex

r=ex.BASE
summary=list(csv.DictReader((r/'manifest.csv').open()))
peaks=[];trace=[];axis_checks=[]

def check_signs(name,data,imu,first):
    """Compare successive ATT-derived body rates with IMU means over exactly those intervals."""
    att=ex.table(data,'ATT')
    t=att['TimeUS']/1e6
    ti=imu['TimeUS']/1e6
    gi=np.column_stack([imu[z] for z in ex.COLUMNS[:3]])
    angles=np.unwrap(np.deg2rad(np.column_stack([att[k] for k in ['Roll','Pitch','Yaw']])),axis=0)
    phi,theta,_=(.5*(angles[1:]+angles[:-1])).T
    dphi,dtheta,dpsi=(np.diff(angles,axis=0)/np.diff(t)[:,None]).T
    approx=np.column_stack([dphi-dpsi*np.sin(theta),
                            dtheta*np.cos(phi)+dpsi*np.sin(phi)*np.cos(theta),
                            -dtheta*np.sin(phi)+dpsi*np.cos(phi)*np.cos(theta)])
    ix=ti.searchsorted(t,side='right')
    gc=np.vstack((np.zeros((1,3)),gi.cumsum(axis=0)))
    av=(gc[ix[1:]]-gc[ix[:-1]])/np.maximum(1,np.diff(ix)[:,None])
    valid=(np.abs(theta)<np.deg2rad(70)) & (t[:-1]>=first) & (np.diff(t)<.2) & (np.diff(ix)>=3) & (t[1:]<=ti[-1])
    return dict(id=name,n=int(valid.sum()),**{k:float(np.corrcoef(av[valid,i],approx[valid,i])[0,1])
                for i,k in enumerate(['corr_gyr_x','corr_gyr_y','corr_gyr_z'])})
with tarfile.open(ex.SRC) as a:
    for row in summary:
        name=row['id']
        raw=a.extractfile("ArduCrash/"+name).read()
        d=ex.read(raw)
        imu=ex.table(d,"IMU")
        if not imu:
            assert name=='flight_2_1' and row['status']=='excluded_no_IMU'
            continue
        arr=np.load(r/'npz'/(name+'.npz'),allow_pickle=False)
        t=arr["t"]; x=arr["x"]
        us=ex.times_us(imu)
        assert x.shape==(int(row['n']),6) and x.dtype==np.dtype('float32') and np.allclose(np.diff(t),.1)
        vals=np.column_stack([imu[k]for k in ex.COLUMNS])
        assert max(imu['index'])<int(row['crashcheck_line'])
        # Direct summation, independent of the cumulative-sum extraction.
        for j in np.linspace(0,len(t)-1,16).astype(int):
            end=round(t[j]*1e6)
            mask=(us>end-100000)&(us<=end)
            assert np.allclose(vals[mask].mean(0),x[j],atol=1e-6)
        if 'cmd' in arr:
            assert np.isfinite(arr['cmd']).all() and np.isfinite(arr['meas']).all() and arr['att_valid'].all()
            assert np.all(t<float(row['crashcheck_s']))
            axis_checks.append(check_signs(name,d,imu,t[0]-.1))
        anchor='crash_detector' if row['crashcheck_s'] else 'last_IMU'
        anchor_t=float(row['crashcheck_s'] or row['source_end_s'])
        tm=us/1e6
        vi=(tm>anchor_t-30)&(tm<=anchor_t)
        acc=np.linalg.norm(vals[vi,3:],axis=1)
        gyro=np.linalg.norm(vals[vi,:3],axis=1)
        dt=tm[vi]-anchor_t
        peak_dt=dt[np.argmax(acc)]
        peaks.append(dict(id=name,anchor=anchor,anchor_s=anchor_t,raw_n=len(dt),
                          peak_acc_mps2=round(float(acc.max()),6),peak_delta_s=round(float(peak_dt),6)))
        for t0,ai,gi in zip(dt,acc,gyro):
            trace.append(dict(id=name,anchor=anchor,delta_s=round(float(t0),6),acc_mps2=round(float(ai),6),gyro_rads=round(float(gi),6)))
ex.export_csv('terminal_peaks.csv',peaks)
ex.export_csv('terminal_trace.csv',trace)
ex.export_csv('axis_check.csv',axis_checks)
assert len(peaks)==7 and len([r for r in peaks if r['anchor']=='crash_detector'])==5
print('Verified 16 independent averages per sequence across 7 exports.')
print('Peak and trace files contain two different anchors. See README.md.')
