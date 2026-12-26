"""Sentence split of the BART and Flan-T5 adapters (280 train / 60 validation / 60 test sentences of ZuCo 1.0 SR).

The program that first wrote the split was not kept. This rule was recovered afterwards from the stored split and
reproduces it exactly: unique sentences in order of first appearance over the sorted feature files, shuffled with
random.Random(42). Run data/zuco1/extract.py SR first.

    python data/zuco1/make_split.py        writes WORK/bart_split/zuco_sr_splits.json
"""
import json
import pickle
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
import paths


def make_split(feature_dir):
    texts = {}
    for path in sorted(Path(feature_dir).glob("SR_*.pkl")):
        with path.open("rb") as f:
            for sentence in pickle.load(f):
                if isinstance(sentence, dict) and sentence.get("text"):
                    texts.setdefault(sentence["text"], None)
    texts = list(texts)
    if len(texts) != 400:
        raise SystemExit(f"expected 400 unique sentences, found {len(texts)}")
    random.Random(42).shuffle(texts)
    return {"train": texts[:280], "val": texts[280:340], "test": texts[340:]}


def main():
    out = paths.WORK / "bart_split/zuco_sr_splits.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    split = make_split(paths.WORK / "reading/features")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, ensure_ascii=False, indent=2))
    print(out, {k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()
