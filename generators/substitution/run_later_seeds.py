"""PROTOCOL.md, part 1: saved EEG-trained BART checkpoints (train_later_seeds.py), test input replaced. No training.
  run_later_seeds.py eeg SEED | run_later_seeds.py sub SEED | run_later_seeds.py controller GPU
The original source is hash-checked and executed from memory with its training part cut out. Output goes to
$EEG2TEXT_WORK/followup/substitution_later_seeds. CKPT holds the hashes of our checkpoints; new ones need their own entries."""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import csv, hashlib, json, os, subprocess, sys, time
from pathlib import Path
H = _paths.WORK; HERE = H/'followup/substitution_later_seeds'
SRC = _paths.code('train_bart_final.py'); R10 = H/'followup/R10'
SRC_SHA = '3099f2d2c37cb58e074158b18cb35420a06cde91459860368af4a66bc0a9ab74'
DATA = {'train': 'acc87269', 'val': '363a8a99', 'test': '06f40e17'}
CKPT = {101: 'f66f097bef9956e233778565a4a0822242155f7264f36fe989f25635bb397fdd', 503: '2c7f9918695c1e55671d4de6684893f436c14a7cdd34a2895b3836b742ad7667',
        907: '5120af618e002a51319218ebc5a146a9b62b41eef68455b9532bf57f2d6b4f6a', 1613: '4cc84c465c34b24dc76d1747450ebde156bf2ccafece6009b9567beaa8503678',
        2027: 'e68af0312f00562f70f73e4f7792011eb7df6a02c4a4b0034bdfccf764e79b13'}

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def get(p): return json.loads(Path(p).read_text())
def put(p, d): Path(p).write_text(json.dumps(d, indent=1)+'\n')
def read(p):
    with Path(p).open(newline='') as f: return list(csv.DictReader(f))

def worker(stage, seed):
    ck = R10/f'eeg_seed{seed}/R9_encoder_state.pt'
    assert sha(SRC) == SRC_SHA and sha(ck) == CKPT[seed]
    for k, h in DATA.items(): assert sha(H/f'bart_adapter/data_v2/{k}.pkl').startswith(h), k
    s = SRC.read_text(); marks = ['opt = torch.optim.AdamW', 'def loader(phase):', 'out = ROOT / "results"', '# Free generation: no target tokens passed to decoder.']
    assert all(s.count(m) == 1 for m in marks); a, b, c, d = [s.index(m) for m in marks]
    sys.argv = [str(SRC), '--mode', 'eeg', '--seed', str(seed), '--epochs', '1', '--batch-size', '16', '--lr', '2e-05', '--tag', 'R10']
    g = {'__file__': str(SRC), '__name__': '__main__'}
    exec(compile(s[:a]+s[b:c], str(SRC), 'exec'), g)          # data, donors, noise statistics, model class, loader
    import torch
    g['model'].load_state_dict(torch.load(ck, map_location='cuda', weights_only=True), strict=True); g['history'] = []
    if stage == 'sub':
        assert get(HERE/'gate.json')['pass'] is True
        put(HERE/f'donors_seed{seed}.json', [[int(i), int(g['donors']['test'][1][i])] for i in g['donors']['test'][0]])
    for mode in (['eeg'] if stage == 'eeg' else ['shuffle', 'noise']):
        g['args'].mode = mode; g['out'] = HERE/f'{mode}_seed{seed}'; g['out'].mkdir()
        exec(compile(s[d:], str(SRC), 'exec'), g)              # original generation and scoring

def stage(name, gpu):
    ps = {}
    env = {**os.environ, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': gpu, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
           'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    for s in CKPT:
        with (HERE/f'logs/{name}_{s}.log').open('x') as log:
            ps[s] = subprocess.Popen([str(_paths.PYTHON), '-B', __file__, name, str(s)], env=env, stdout=log, stderr=subprocess.STDOUT)
    ex = {s: p.wait() for s, p in ps.items()}; print(name, ex, flush=True); assert not any(ex.values()), 'mechanical failure, see logs'

def controller(gpu):
    (HERE/'logs').mkdir(parents=True); t = time.time()
    put(HERE/'START.json', dict(time=time.strftime('%F %T %z'), gpu=gpu, protocol_sha256=sha(Path(__file__).with_name('PROTOCOL.md')), runner_sha256=sha(__file__)))
    stage('eeg', gpu); res = {}
    for s in CKPT:
        a, b = HERE/f'eeg_seed{s}', R10/f'eeg_seed{s}'; x, y = read(a/'predictions.csv'), read(b/'predictions.csv'); m, n = get(a/'metrics.json'), get(b/'metrics.json')
        diff = sum(p != q for p, q in zip(x, y)); gap = max(abs(m[k]-n[k]) for k in ('bleu1', 'token_f1', 'retrieval_top1', 'retrieval_mean_rank'))
        res[s] = dict(ok=len(x) == len(y) == 602 and diff == 0 and gap <= 1e-9, rows_different=diff, largest_metric_gap=gap, bleu1=m['bleu1'], bleu1_stored=n['bleu1'])
    ok = all(r['ok'] for r in res.values()); put(HERE/'gate.json', {'pass': ok, 'seeds': res}); print('GATE', ok, res, flush=True)
    if ok: stage('sub', gpu)
    put(HERE/'FINISHED.json', dict(time=time.strftime('%F %T %z'), gate=ok, seconds=round(time.time()-t)))

if __name__ == '__main__':
    controller(sys.argv[2]) if sys.argv[1] == 'controller' else worker(sys.argv[1], int(sys.argv[2]))
