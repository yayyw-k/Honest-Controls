#!/usr/bin/env bash
# Fetch the third-party repositories at the commits we audited and apply our small patches.
# The repositories have their own licences; read them first (see THIRD_PARTY_NOTICES.md).
#   bash baselines/setup.sh [eeg-to-text] [semkey] [spikegpt-backbone]      (default: eeg-to-text semkey)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
WORK="$(python3 "$REPO/paths.py" WORK)"

fetch() {  # folder url commit
  if [[ -e "$HERE/$1" ]]; then echo "$HERE/$1 exists; remove it to fetch again" >&2; exit 1; fi
  git clone --quiet --no-checkout "$2" "$HERE/$1"
  git -C "$HERE/$1" -c core.autocrlf=false checkout --quiet "$3"
}

for name in "${@:-eeg-to-text semkey}"; do for target in $name; do
  case "$target" in
    eeg-to-text)
      fetch EEG-To-Text https://github.com/MikeWangWZHL/EEG-To-Text a07cf91452a4ee67eb413c38ff7bab56c6987545
      cd "$HERE/EEG-To-Text"
      git apply --unidiff-zero "$HERE/patches/eeg-to-text_empty_fixation.patch"
      cp model_decoding.py model_decoding_audit.py
      git apply --unidiff-zero "$HERE/patches/eeg-to-text_model_decoding_audit.patch"
      mkdir -p "$WORK"
      [[ -e "$WORK/datasets" ]] || ln -s "$HERE/EEG-To-Text/dataset" "$WORK/datasets" ;;
    semkey)
      fetch SemKey https://github.com/xmed-lab/SemKey 9db87a35c11be53d5132ea592a3dfe17753f354b
      cd "$HERE/SemKey"
      git apply "$HERE/patches/semkey_resume.patch"
      mkdir -p "$WORK"
      [[ -e "$WORK/semkey" ]] || ln -s "$HERE/SemKey" "$WORK/semkey" ;;
    spikegpt-backbone)
      git clone --quiet https://github.com/ridgerchu/SpikeGPT "$HERE/SpikeGPT"
      mkdir -p "$HERE/spikegpt_eeg2text/code/external"
      [[ -e "$HERE/spikegpt_eeg2text/code/external/SpikeGPT" ]] || ln -s ../../../SpikeGPT "$HERE/spikegpt_eeg2text/code/external/SpikeGPT" ;;
    *) echo "unknown target: $target" >&2; exit 2 ;;
  esac
  echo "ready: $target"
done; done
