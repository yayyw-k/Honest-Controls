"""BART adapter with five more training seeds (101, 503, 907, 1613, 2027). Same source and settings as bart/run_final.sh.

    python generators/substitution/train_later_seeds.py MODE SEED     MODE: eeg, shuffle, noise, zero_length or eye

The training call of the original script, without the encoder probe that followed it there. The source is hash-checked and
executed from memory with only its output folder changed; the weights of the EEG models are kept for run_later_seeds.py.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import hashlib, json, sys
from pathlib import Path
SRC = _paths.code('train_bart_final.py'); R10 = _paths.WORK/'followup/R10'
SRC_SHA = '3099f2d2c37cb58e074158b18cb35420a06cde91459860368af4a66bc0a9ab74'
SEEDS = (101, 503, 907, 1613, 2027); MODES = ('eeg', 'shuffle', 'noise', 'zero_length', 'eye')

if __name__ == '__main__':
    mode, seed = sys.argv[1], int(sys.argv[2])
    assert mode in MODES and seed in SEEDS and hashlib.sha256(SRC.read_bytes()).hexdigest() == SRC_SHA
    out = R10/f'{mode}_seed{seed}'; assert not out.exists(), 'already run'
    s = SRC.read_text(); old = 'out = ROOT / "results" / args.tag / f"{args.mode}_seed{args.seed}"'; assert s.count(old) == 1
    s = s.replace(old, f'out = Path({str(out)!r})')
    sys.argv = [str(SRC), '--mode', mode, '--seed', str(seed), '--epochs', '1', '--batch-size', '16', '--lr', '2e-5', '--tag', 'v5']
    g = {'__file__': str(SRC), '__name__': '__main__'}
    exec(compile(s, str(SRC), 'exec'), g)
    if mode == 'eeg':
        import torch
        p = out/'R9_encoder_state.pt'; torch.save(g['model'].state_dict(), p)
        (out/'R9_checkpoint.json').write_text(json.dumps({'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}))
