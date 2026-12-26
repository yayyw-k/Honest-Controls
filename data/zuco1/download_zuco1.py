"""Download the word-level Matlab files of ZuCo 1.0 (OSF q3zws).  Resumes and checks sizes."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import json, os, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
OUT = str(_paths.WORK/'reading'/'data/zuco1')
def ls(u):
    out = []
    while u:
        d = json.load(urllib.request.urlopen(u, timeout=120)); out += d['data']; u = d['links'].get('next')
    return out
jobs = []
for f in ls('https://api.osf.io/v2/nodes/q3zws/files/osfstorage/'):
    name = f['attributes']['name']
    if name == 'task_materials':
        for s in ls(f['relationships']['files']['links']['related']['href']):
            jobs.append(('task_materials', s['attributes']['name'], s['attributes']['size'], s['links']['download']))
    if 'task' not in name or name == 'task_materials': continue
    tag = name.split()[-1].replace('-', '').strip()            # SR / NR / TSR
    for s in ls(f['relationships']['files']['links']['related']['href']):
        if s['attributes']['name'] != 'Matlab files': continue
        for x in ls(s['relationships']['files']['links']['related']['href']):
            a = x['attributes']; jobs.append((tag, a['name'], a['size'], x['links']['download']))
def get(j):
    tag, name, size, url = j
    d = os.path.join(OUT, tag); os.makedirs(d, exist_ok=True); p = os.path.join(d, name)
    for _ in range(5):
        if os.path.exists(p) and os.path.getsize(p) == size: return f'OK {tag}/{name} {size}'
        subprocess.run(['curl', '-sSL', '--retry', '5', '-C', '-', '-o', p, url])
    return f'BAD {tag}/{name} have={os.path.getsize(p) if os.path.exists(p) else 0} want={size}'
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(get, jobs))
for r in res: print(r)
bad = [r for r in res if r.startswith('BAD')]
print(f'RESULT files={len(res)} bad={len(bad)}'); sys.exit(1 if bad else 0)
