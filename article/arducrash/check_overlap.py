"""Validate ArduCrash holdout isolation against the independently decoded ArduLogs manifest."""
from pathlib import Path
from collections import defaultdict
import csv

d=Path(__file__).resolve().parent
source=d.parent/'ardulogs'
def get(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

fp=get(d/'fingerprints.csv')
inv={row['flight']:row for row in get(source/'flights.csv')}
included={r['flight'] for r in get(source/'manifest.csv')}
matches=defaultdict(list)
for a in get(source/'cross_matches.csv'):
    matches[a['crash'],a['flight']].append(a['matched'])
    assert a['flight'] in inv and a['flight'] not in included
    assert inv[a['flight']]['status']=='cross_match'
pairs=[]
for (case,flight),keys in sorted(matches.items()):
    a=next(c for c in fp if c['id']==case)
    for key in keys:
        if key in a and key in inv[flight]:
            assert a[key] and a[key]==inv[flight][key]
    pairs.append(dict(arducrash=case,ardulogs=flight,shared_fingerprints=','.join(sorted(keys)),ardulogs_training_excluded=True))
with (d/'cross_audit.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(pairs[0]))
    w.writeheader()
    w.writerows(pairs)
print('Excluded matches',len(pairs),'of',len(fp),'ArduCrash cases.')
print('ArduLogs selected IDs',len(included))
