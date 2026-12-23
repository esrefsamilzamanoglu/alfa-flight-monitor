"""Extract the published SDM wheel and adapt Python-only imports in project copies."""
from pathlib import Path
import hashlib
import re
import urllib.request
import json
import zipfile

wheel = Path('structured_data_models-0.4.0-py3-none-any.whl')
if not wheel.exists():
    info = json.load(urllib.request.urlopen('https://pypi.org/pypi/structured-data-models/0.4.0/json'))
    item = next(v for v in info['urls'] if v['filename'] == wheel.name)
    wheel.write_bytes(urllib.request.urlopen(item['url']).read())
if hashlib.sha256(wheel.read_bytes()).hexdigest() != '97f9422389a6dab2b26835a363d4f9630b05e7f599f07d40a08c0f9db017ef42':
    raise ValueError("SDM checksum mismatch")
vendor=Path("vendor")
with zipfile.ZipFile(wheel) as z:
    for name in z.namelist():
        if name.startswith("sdm/") and '..' not in name:
            z.extract(name,vendor)
changes=[]
for root in ['sdm']:
    for f in (vendor/root).rglob('*.py'):
        s=f.read_text()
        t=s.replace('from enum import StrEnum','from strenum import StrEnum')
        t=re.sub(r"(?m)^from typing import (?=.*\b(?:Self|override)\b)",'from typing_extensions import ',t)
        if s!=t:
            changes.append(str(f))
            f.write_text(t)
print('Adjusted imports in',len(changes),'files under vendor/')
