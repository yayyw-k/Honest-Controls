"""Test-time input substitution on EEG-trained generators, seeds 42, 123, 312, 2026 and 3407 (PROTOCOL.md, part 2).
  run_first_seeds.py worker bart|flan|bt SEED      one GPU; retrains the EEG model with the original source, replays, then substitutes
  run_first_seeds.py controller               GPU 0: bt. GPU 1: bart, then flan. One run at a time per GPU; seed 42 first, and a model stops at its first failed replay
Original sources are read, hash-checked and executed from memory; output goes to $EEG2TEXT_WORK/followup/substitution_first_seeds.
The stored EEG runs of T01 must exist: each retrained model has to reproduce its stored output exactly before an input is replaced."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv, hashlib, importlib.util, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
H = _paths.WORK; HERE = H/'followup/substitution_first_seeds'; CODE = _paths.REPO/'generators'
PY = _paths.PYTHON
SEEDS = (42, 123, 312, 2026, 3407)
BART = CODE/'bart/train_bart_final.py'
BTD = H/'braintranslator'; BT = CODE/'braintranslator/run_extended_30ep.py'
X3B = H/'followup/T5_adapter_1220_X3b'; Y3 = H/'followup/T5_adapter_1220_X3b_seeds5'
PINS = {BART: '3099f2d2c37cb58e074158b18cb35420a06cde91459860368af4a66bc0a9ab74',
        BT: '546877d0890214940c81742db82be2a2e9a23ea7d08f53842cd1999a2093cb3e',
        _paths.EEG_TO_TEXT/'model_decoding_audit.py': '2f98f949e88563c35d844859cefaa6a7284bc2023d9a6a653982b80b75296a39',
        CODE/'flan_t5/x3b.py': '680c7b0ac97c54ce4c07d6ed20949e8bc79de697eb767f263067117bdbbe875b',
        CODE/'flan_t5/y3.py': 'c03ca042f0a654ce6d3cc55a4a2cb0f8ff6b99c6a0f9f01e3ebd96e14b07d8c0'}
DATA = {'train': 'acc87269', 'val': '363a8a99', 'test': '06f40e17'}
TOL = 1e-9; N = {'bart': 602, 'flan': 602, 'bt': 371}

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def get(p): return json.loads(Path(p).read_text())
def put(p, d):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_name(p.name+'.tmp')
    t.write_text(json.dumps(d, indent=1)+'\n'); t.replace(p)
def read(p):
    with Path(p).open(newline='') as f: return list(csv.DictReader(f))
def once(s, old, new):
    assert s.count(old) == 1, ('patch', old, s.count(old)); return s.replace(old, new)
def flan_root(seed): return X3B if seed in (42, 123, 312) else Y3
def stored(fam, mode, seed):
    if fam == 'bart': return H/f'bart_adapter/results/final/{mode}_seed{seed}'
    if fam == 'flan': return flan_root(seed)/f'runs/natural_rho0_{mode}_seed{seed}'
    return BTD/f'results_extended_30ep/{mode}_seed{seed}'
def outdir(fam, mode, seed):
    if fam == 'flan' and mode == 'eeg': return HERE/f'flan/runs/natural_rho0_eeg_seed{seed}'
    return HERE/fam/f'{mode}_seed{seed}'

def gate(fam, seed):
    """Compare the replayed EEG run with the stored one. Shuffle and noise are generated only after an exact match."""
    a, b = outdir(fam, 'eeg', seed), stored(fam, 'eeg', seed)
    x, y, m, n = read(a/'predictions.csv'), read(b/'predictions.csv'), get(a/'metrics.json'), get(b/'metrics.json')
    keys = [k for k, v in n.items() if isinstance(v, (int, float)) and k != 'elapsed_seconds']
    diff = sum(p != q for p, q in zip(x, y)); gap = max(abs(m[k]-n[k]) for k in keys)
    hist = max(abs(p[k]-q[k]) for p, q in zip(m['history'], n['history']) for k in q if k != 'seconds')
    ok = len(x) == len(y) == N[fam] and diff == 0 and gap <= TOL
    put(HERE/fam/f'gate/seed{seed}.json', dict(ok=ok, rows=len(x), rows_different=diff, largest_metric_gap=gap,
        largest_loss_history_gap=hist, epochs=[len(m['history']), len(n['history'])], bleu1_new=m['bleu1'], bleu1_stored=n['bleu1'],
        predictions_sha256=[sha(a/'predictions.csv'), sha(b/'predictions.csv')]))
    print('GATE', fam, seed, ok, diff, gap, flush=True)
    if not ok:
        print('STOP: replay gate failed; no substituted input is generated for this seed', flush=True); raise SystemExit(3)

def after_adapter(g):
    """Called at the end of the BART / Flan-T5 source, inside its namespace. TAIL is its own generation and scoring block."""
    fam, seed = g['SUB_FAMILY'], g['args'].seed
    gate(fam, seed)
    ids, mp = g['donors']['test']
    put(HERE/fam/f'donors/seed{seed}.json', [[int(i), int(mp[i])] for i in ids])
    for mode in ('shuffle', 'noise'):
        g['args'].mode = mode; g['out'] = outdir(fam, mode, seed); g['out'].mkdir(parents=True)
        exec(compile(g['SUB_TAIL'], 'tail', 'exec'), g)

def after_bt(g):
    seed = g['a'].seed; gate('bt', seed)
    for mode in ('shuffle', 'noise'):
        g['a'].mode = mode; g['rng'] = np.random.default_rng(seed); g['noise_stats'].clear()
        for k in ('train', 'dev', 'test'): last = g['make_input'](g['data'][k], k)   # same draw order as the original run
        g['test'] = last
        g['out'] = outdir('bt', mode, seed); g['out'].mkdir(parents=True)
        exec(compile(g['SUB_TAIL'], 'tail', 'exec'), g)
        if mode == 'noise':
            old = get(stored('bt', 'noise', seed)/'metrics.json')['noise_stats']
            put(HERE/f'bt/noise_check/seed{seed}.json', dict(identical=old == g['noise_stats'], new=g['noise_stats'], stored=old))

ADAPTER_TAIL = '# Free generation: no target tokens passed to decoder.'
BT_TAIL = '# Teacher forcing OFF.'
CALL = "\nimport sys as _s; _s.modules['__main__'].{}(globals())\n"
def with_after(s, fam, marker, fn):
    assert s.count(marker) == 1
    return f'SUB_FAMILY={fam!r}\nSUB_TAIL={s[s.index(marker):]!r}\n' + s + CALL.format(fn)

def worker(fam, seed):
    for p, h in PINS.items(): assert sha(p) == h, p
    assert seed in SEEDS and shutil.disk_usage(H).free > 16*2**30
    if fam in ('bart', 'flan'):
        for k, h in DATA.items(): assert sha(H/f'bart_adapter/data_v2/{k}.pkl').startswith(h), k
    if fam == 'bart':
        s = once(BART.read_text(), 'out = ROOT / "results" / args.tag / f"{args.mode}_seed{args.seed}"', f'out = Path({str(outdir(fam, "eeg", seed))!r})')
        s = with_after(s, fam, ADAPTER_TAIL, 'after_adapter')
        sys.argv = [str(BART), '--mode', 'eeg', '--seed', str(seed), '--epochs', '1', '--batch-size', '16', '--lr', '2e-05', '--tag', 'final']
        exec(compile(s, str(BART), 'exec'), {'__file__': str(BART), '__name__': '__main__'})
    elif fam == 'flan':
        src = flan_root(seed); f = CODE/'flan_t5'/('x3b.py' if src == X3B else 'y3.py'); root = HERE/'flan'
        for d in ('scales', 'initializations'):    # frozen inputs of the stored run; its own code asserts the initial weights against them
            (root/d).mkdir(parents=True, exist_ok=True); shutil.copyfile(src/d/f'seed{seed}.json', root/d/f'seed{seed}.json')
        sp = importlib.util.spec_from_file_location('orig_flan', f); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
        orig = m.patch_source
        m.patch_source = lambda s, out, mp: with_after(orig(s, out, mp), 'flan', ADAPTER_TAIL, 'after_adapter')
        rr = get(stored('flan', 'eeg', seed)/'run_report.json')
        assert (rr['lr'], rr['epochs'], rr['scale_arm']) == (2e-5, 3, 'sE')
        m.worker(root, Path((src/'snapshot_path.txt').read_text().strip()), 'natural', 0., 'eeg', seed, 2e-5, 3, 'sE')
    else:
        os.chdir(_paths.EEG_TO_TEXT); sys.path.insert(0, str(_paths.EEG_TO_TEXT))
        s = once(BT.read_text(), 'out = root / "results_extended_30ep" / f"{a.mode}_seed{a.seed}"', f'out = Path({str(outdir(fam, "eeg", seed))!r})')
        s = with_after(s, fam, BT_TAIL, 'after_bt')
        sys.argv = [str(BT), '--mode', 'eeg', '--seed', str(seed)]
        exec(compile(s, str(BT), 'exec'), {'__file__': str(BT), '__name__': '__main__'})
    put(HERE/fam/f'done/seed{seed}.json', dict(finished=time.strftime('%F %T'), runner_sha256=sha(__file__)))

QUEUE = {'0': ('bt',), '1': ('bart', 'flan')}
def busy(gpu): return subprocess.run(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.split()

def lane(gpu, status):
    for fam in QUEUE[gpu]:
        st = status[fam] = dict(gpu=gpu, exit={}, seconds={}, stopped=False)
        for s in SEEDS:
            th = '2' if fam == 'bt' else '4'; t = time.time()
            env = {**os.environ, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': gpu, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                   'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': th, 'MKL_NUM_THREADS': th, 'OPENBLAS_NUM_THREADS': th, 'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
            with (HERE/f'logs/{fam}_{s}.log').open('x') as log:
                code = subprocess.run([str(PY), '-B', '-u', __file__, 'worker', fam, str(s)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            st['exit'][s] = code; st['seconds'][s] = round(time.time()-t); print(time.strftime('%T'), fam, s, 'exit', code, st['seconds'][s], 's', flush=True)
            if code: st['stopped'] = True; break     # 3 = replay differs, other = mechanical failure

def controller():
    assert not any(busy(g) for g in QUEUE), 'GPU in use by someone else'
    (HERE/'logs').mkdir(parents=True); status = {}
    put(HERE/'START.json', dict(time=time.strftime('%F %T %z'), queue=QUEUE, protocol_sha256=sha(Path(__file__).with_name('PROTOCOL.md')), runner_sha256=sha(__file__)))
    th = [threading.Thread(target=lane, args=(g, status)) for g in QUEUE]
    [t.start() for t in th]; [t.join() for t in th]
    put(HERE/'FINISHED.json', dict(time=time.strftime('%F %T %z'), **status))

if __name__ == '__main__':
    if sys.argv[1] == 'worker': worker(sys.argv[2], int(sys.argv[3]))
    else: controller()
