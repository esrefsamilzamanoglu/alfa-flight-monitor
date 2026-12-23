"""Download the two public Zenodo data files, checking their published digests."""
from pathlib import Path
import hashlib, urllib.request, os, time, zipfile
from concurrent.futures import ThreadPoolExecutor
base='https://zenodo.org/api/records/11525490/files/'
name='ArduLogs.zip'
length=1404254405
goal='d474999084fd664212b041ea380a869c'
target=Path(name)
tmp=Path(name+'.part')
def verify(path,desired):
    with path.open("rb") as f:
        if hashlib.file_digest(f,'md5').hexdigest()!=desired:raise ValueError("Checksum mismatch")
def part(i):
    start=i*chunk
    end=min(length-1,start+chunk-1)
    for wait in range(5):
        try:
            req=urllib.request.Request(base+name+'/content',headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(req,timeout=90) as r:
                if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{length}':
                    raise ValueError('Range response failed')
                with tmp.open('r+b') as f:
                    f.seek(start)
                    while b:=r.read(2**20):f.write(b)
                    if f.tell()!=end+1:raise ValueError('Truncated chunk')
            print('Part',i,round(time.time()-t0,1),flush=True)
            return
        except Exception as e:
            print('retry',i,e,flush=True)
            if wait==4:raise
            time.sleep(2**wait+1)
if __name__=='__main__':
    t0=time.time()
    if not target.exists():
        with tmp.open('wb') as f:f.truncate(length)
        chunk=24*1024*1024
        with ThreadPoolExecutor(4) as ex:list(ex.map(part,range((length+chunk-1)//chunk)))
        verify(tmp,goal)
        os.replace(tmp,target)
    else:verify(target,goal)
    print('Verified',name,goal,flush=True)
    ev=Path('ArduEvents.csv')
    if not ev.exists(): 
        ev.write_bytes(urllib.request.urlopen(base+ev.name+'/content',timeout=30).read())
    verify(ev,'449db35c3090a6d6a97a88ce8447583a')
    print('Verified',ev,flush=True)
