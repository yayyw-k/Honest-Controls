"""Preprocessing of the listening EEG (OpenNeuro ds004408 = Broderick 2018 / Di Liberto 2015, audiobook 'The Old Man and the Sea').

EEG  : BioSemi 128 ch (512 Hz, no reference) → average reference without bad channels (channels.tsv), spherical interpolation, 0.5–15 Hz, 100 Hz, cut to the audio length → bro_feat/sub-XXX_run-YY.npz
Stim : wav → envelope (|hilbert|^0.6, 8 Hz low-pass) and onsets (envelope increase, half-wave rectified), 100 Hz → bro_feat/stim_run-YY.npz
       TextGrid words tier → words (start, end, word)
EEG recording start ≠ audio start (the README says they are aligned, but the audio starts 2–22 s late depending on the run).
  → For each run, find the lag that maximises the sum over channels of the squared cross-correlation between 1–8 Hz EEG and the envelope, and subtract a 100 ms brain latency to get the audio start.
    The peak/median ratio (align_ratio) is saved; below 3 the alignment is uncertain (excluded from the probes).

Usage: python data/listening/broderick_extract.py stim | python data/listening/broderick_extract.py <sub-XXX> ...
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import paths as _paths
import os, sys, re, glob
import numpy as np, pandas as pd

ROOT = str(_paths.WORK/'reading')
DATA = f'{ROOT}/data/broderick'
OUT = f'{ROOT}/bro_feat'
FS = 100


def textgrid_words(path):
    t = open(path, encoding='utf-8', errors='ignore').read()
    tier = t[t.index('name = "words"'):]
    out = []
    for a, b, w in re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', tier):
        w = w.strip()
        if w and w.lower() not in ('sil', 'sp', '<unk>'):
            out.append((float(a), float(b), w))
    return out


def stim(run):
    from scipy.io import wavfile
    from scipy.signal import hilbert, butter, sosfiltfilt, resample_poly
    fs, x = wavfile.read(f'{DATA}/stimuli/audio{run:02d}.wav')
    x = x.astype(np.float64); x = x.mean(1) if x.ndim > 1 else x
    env = np.abs(hilbert(x)) ** 0.6
    env = sosfiltfilt(butter(4, 8, fs=fs, output='sos'), env)
    from math import gcd
    g = gcd(int(fs), FS); env = resample_poly(env, FS // g, int(fs) // g)
    env = np.clip(env, 0, None); ons = np.clip(np.diff(env, prepend=env[0]), 0, None)
    W = textgrid_words(f'{DATA}/stimuli/audio{run:02d}.TextGrid')
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f'{OUT}/stim_run-{run:02d}.npz', env=env.astype(np.float32), onset=ons.astype(np.float32),
                        w_on=np.array([w[0] for w in W]), w_off=np.array([w[1] for w in W]), word=np.array([w[2] for w in W]),
                        dur=len(x) / fs)
    print(f'stim run{run:02d}: {len(x)/fs:.1f}s words={len(W)}', flush=True)


def align(X, env, latency=10):
    """Estimate the audio start sample: lag with the largest summed squared cross-correlation over 1–8 Hz EEG channels − latency (100 ms)."""
    from scipy.signal import butter, sosfiltfilt, fftconvolve
    sos = butter(4, [1, 8], btype='band', fs=FS, output='sos')
    x = sosfiltfilt(sos, X, axis=1); x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
    e = sosfiltfilt(sos, np.asarray(env, float)); e = (e - e.mean()) / (e.std() + 1e-12)
    extra = x.shape[1] - len(e)
    lags = np.arange(0, max(1, extra + latency + 1)); tot = np.zeros(len(lags))
    for c in range(x.shape[0]):
        cc = fftconvolve(x[c], e[::-1], mode='full'); k = lags + len(e) - 1; ok = k < len(cc)
        tot[ok] += (cc[k[ok]] / len(e)) ** 2
    j = int(tot.argmax())
    off = int(np.clip(lags[j] - latency, 0, max(0, extra)))
    return off, float(tot[j] / (np.median(tot) + 1e-12))


def subject(sub):
    import mne
    for vhdr in sorted(glob.glob(f'{DATA}/{sub}/eeg/{sub}_task-listening_run-*_eeg.vhdr')):
        run = int(re.search(r'run-(\d+)', vhdr).group(1))
        dst = f'{OUT}/{sub}_run-{run:02d}.npz'
        if os.path.exists(dst): continue
        st = np.load(f'{OUT}/stim_run-{run:02d}.npz')
        ct = pd.read_csv(vhdr.replace('_eeg.vhdr', '_channels.tsv'), sep='\t')
        eeg = ct[ct.type.str.upper() == 'EEG'].name.tolist()
        bads = ct[(ct.type.str.upper() == 'EEG') & (ct.status == 'bad')].name.tolist()
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose='error').pick(eeg)
        raw.set_montage('biosemi128', verbose='error')
        raw.info['bads'] = bads                                          # bad channels from channels.tsv
        raw.set_eeg_reference('average', verbose='error')                # bad channels are left out of the average
        raw.interpolate_bads(reset_bads=True, verbose='error')           # interpolated so that channels match across participants
        raw.filter(0.5, 15.0, verbose='error')
        raw.resample(FS, verbose='error')
        X = raw.get_data() * 1e6
        T = int(round(float(st['dur']) * FS))
        off, ratio = align(X, st['env'])
        X = X[:, off:off + T]
        np.savez_compressed(dst, eeg=X.astype(np.float32), ch=np.array(eeg), offset=off, align_ratio=ratio)
        print(f'{sub} run{run:02d}: ch={X.shape[0]} T={X.shape[1]} (audio {T}) offset={off/FS:.2f}s ratio={ratio:.1f}', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'stim':
        for r in range(1, 21):
            if os.path.exists(f'{DATA}/stimuli/audio{r:02d}.wav'): stim(r)
    else:
        for s in sys.argv[1:]: subject(s)
