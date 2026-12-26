"""Download a whole OpenNeuro dataset from the public S3 bucket listing.  Resumes and checks sizes.
Usage: python data/listening/download_openneuro.py ds004408 OUT_FOLDER [stimuli]   (third argument = only this sub-folder)"""
import os, re, subprocess, sys, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
DS, OUT = sys.argv[1], sys.argv[2]
SUB = (sys.argv[3].strip('/') + '/') if len(sys.argv) > 3 else ''
B = 'https://s3.amazonaws.com/openneuro.org'
files, tok = [], None
while True:
    u = f'{B}?list-type=2&prefix={DS}/{SUB}&max-keys=1000' + (f'&continuation-token={urllib.parse.quote(tok)}' if tok else '')
    t = urllib.request.urlopen(u, timeout=120).read().decode()
    files += [(k, int(s)) for k, s in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', t)]
    m = re.search(r'<NextContinuationToken>([^<]+)', t)
    if not m: break
    tok = m.group(1)
files = [(k, s) for k, s in files if not k.endswith('/')]
print('files', len(files), 'GB', round(sum(s for _, s in files) / 1e9, 1), flush=True)
def get(j):
    k, size = j; dst = os.path.join(OUT, k[len(DS) + 1:]); os.makedirs(os.path.dirname(dst), exist_ok=True)
    for _ in range(5):
        if os.path.exists(dst) and os.path.getsize(dst) == size: return f'OK {k}'
        subprocess.run(['curl', '-sSL', '--retry', '5', '-C', '-', '-o', dst, f'{B}/{urllib.parse.quote(k)}'])
    return f'BAD {k} have={os.path.getsize(dst) if os.path.exists(dst) else 0} want={size}'
with ThreadPoolExecutor(8) as ex: res = list(ex.map(get, files))
bad = [r for r in res if r.startswith('BAD')]
for r in bad: print(r)
print(f'RESULT files={len(res)} bad={len(bad)}'); sys.exit(1 if bad else 0)
