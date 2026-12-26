"""Single place for every location used in this repository.

All scripts read and write below WORK. Set EEG2TEXT_WORK to change it; nothing else has to be edited.
Sub-folders of WORK:
  reading/          ZuCo features, FRP files and reading-probe results
  bart_adapter/     BART adapter data (data_v2/) and results
  bart_split/       sentence split used by the BART and Flan-T5 adapters
  braintranslator/  BrainTranslator audit data and results
  semkey/           checkout of the SemKey repository (or a link to it)
  listening/        learned listening decoder: data/, embeddings/, results/
  listening_v1/, listening_remaining/   outputs of listening/final_audit.py and listening/remaining.py
  followup/, stage/                     outputs of the injection, probe and control experiments

`python paths.py NAME` prints one location, for use in shell scripts.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent


def _env(name, default):
    return Path(os.environ.get(name, default)).expanduser()


WORK = _env("EEG2TEXT_WORK", REPO / "work")
EEG_TO_TEXT = _env("EEG_TO_TEXT_ROOT", REPO / "baselines/EEG-To-Text")
SPIKEGPT_ROOT = _env("SPIKEGPT_ROOT", REPO / "baselines/spikegpt_eeg2text/code")
SPIKEGPT_CKPT = _env("SPIKEGPT_CKPT", SPIKEGPT_ROOT / "checkpoints/best_train-eeg.film.pt")
ZUCO2_PICKLE = _env("ZUCO2_PICKLE", WORK / "zuco2/pickle/task2-NR-2.0-dataset.pickle")
HF_HUB = _env("HF_HOME", "~/.cache/huggingface") / "hub"
PYTHON = _env("EEG2TEXT_PYTHON", sys.executable)
PYTHON_LEGACY = _env("EEG2TEXT_PYTHON_LEGACY", sys.executable)
HASHES = REPO / "reviewed_hashes.json"
RESULTS = REPO / "results"

# Scripts that other scripts load by location.
_CODE = {
    "probes/word": ["r9word_original.py", "y4.py"],
    "probes/template": ["master5_artifact_controls.py"],
    "probes/ocular": ["probes.py", "frp_probes.py"],
    "probes/scaling": ["zuco_word_scaling_v2.py"],
    "controls/spikegpt": ["decision.py"],
    "data/zuco1": ["frp_deconv.py", "frp_deconv_matched.py", "frp_extract_matched.py"],
    "generators/bart": ["train_bart_final.py"],
    "generators/semkey": ["semkey_shuffle.py"],
    "injection/bart": ["EA_pilot_1pct_maskaware_v2.py", "EA_full_1214.py", "EA_followup_1214_gpu67.py",
                       "EA3_fixed_gpu67_1215.py", "ea4_original.py", "ea5_original.py"],
    "listening": ["audio.py", "remaining.py", "matched_real_eeg_audit.py"],
}
_WHERE = {name: REPO / folder / name for folder, names in _CODE.items() for name in names}


def code(name):
    """Location of a script in this repository."""
    return _WHERE[name]


def use(*names):
    """Make the folders that hold these scripts importable."""
    for name in names:
        folder = str(_WHERE[name].parent)
        if folder not in sys.path:
            sys.path.insert(0, folder)


if __name__ == "__main__":
    print(globals()[sys.argv[1]])
