from models import *
import sys
steps=int(sys.argv[1]) if len(sys.argv)>1 else 240
name='alfa' if steps==240 else 'equal'
a=np.load('input/alfa.npz')
d=Path('results/ssl');d.mkdir(exist_ok=True,parents=True);x=imu(a['x']);days=a['day']
for s in (17,41,83):
    for day in np.unique(days):
        t=time.time()
        get_encoder(x[days!=day],s,d/f'{name}_{s}_{day}.pt',steps)
        print(round(time.time()-t,2),flush=True)
