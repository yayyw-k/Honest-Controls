"""Helpers for the table scripts. They read files below results/ and compare them with the reported values."""
import csv
import io
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from paths import RESULTS  # noqa: E402

SEEDS = [42, 123, 312, 2026, 3407]
LATER_SEEDS = [101, 503, 907, 1613, 2027]  # BART adapter only
DASH = "–"


def text(path):
    return (RESULTS / path).read_text(encoding="utf-8")


def js(path):
    return json.loads(text(path))


def rows(path):
    return list(csv.DictReader(io.StringIO(text(path), newline="")))


def pick(table, **keys):
    """The single row with these column values."""
    hit = [r for r in table if all(str(r[k]) == str(v) for k, v in keys.items())]
    assert len(hit) == 1, (keys, len(hit))
    return hit[0]


def gate_dose(table, **keys):
    """Gate mark of a template: the smallest dose such that it and every larger tested dose are detected."""
    doses = sorted((float(r["rho"]), r["detected"] == "True") for r in table
                   if float(r["rho"]) > 0 and all(r[k] == v for k, v in keys.items()))
    best = None
    for rho, detected in reversed(doses):
        if not detected:
            break
        best = rho
    return "×" if best is None else "✓" if best == 0.001 else f"✓ ({100 * best:g}%)"


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def sd(values):
    values = list(values)
    m = mean(values)
    return (sum((x - m) ** 2 for x in values) / (len(values) - 1)) ** 0.5


def plain(s):
    return re.sub("[+*†‡%,]", "", str(s).replace("−", "-")).strip()


def digits(s):
    s = plain(s)
    return len(s.split(".")[1]) if "." in s else 0


def rounded(x, n):
    """Round once, from the unrounded value, half up."""
    return str(Decimal(repr(round(float(x), 10))).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP))


def same(reported, value):
    return Decimal(rounded(value, digits(reported))) == Decimal(plain(reported))


class Table:
    """One table of the paper: every cell keeps the reported value, the recomputed value and the file it came from."""

    def __init__(self, name, group, title):
        self.name, self.group, self.title = name, group, title
        self.cells = []

    def _add(self, row, col, reported, value, src, check):
        self.cells.append(dict(row=row, column=col, reported=reported, recomputed=value, source=src, check=check))

    def num(self, row, col, reported, value, src):
        value = float(value)
        self._add(row, col, reported, repr(value), src, "match" if same(reported, value) else "DIFFERENT")

    def ci(self, row, col, reported, lo, hi, src):
        a, b = reported.strip("[]*").split(",")
        lo, hi = float(lo), float(hi)
        ok = same(a, lo) and same(b, hi)
        self._add(row, col, reported, f"[{lo!r}, {hi!r}]", src, "match" if ok else "DIFFERENT")

    def pm(self, row, col, reported, values, src):
        values = [float(v) for v in values]
        a, b = reported.split("±")
        ok = same(a, mean(values)) and same(b, sd(values))
        self._add(row, col, reported, f"{mean(values)!r} ± {sd(values)!r}", src, "match" if ok else "DIFFERENT")

    def eq(self, row, col, reported, value, src):
        """Counts and other exact values."""
        self._add(row, col, reported, str(value), src, "match" if plain(reported) == plain(value) else "DIFFERENT")

    def flag(self, row, col, reported, ok, src):
        """A tick mark whose rule is evaluated from the stored files."""
        self._add(row, col, reported, "✓" if ok else "×", src, "match" if (reported == "✓") == bool(ok) else "DIFFERENT")

    def dash(self, *cells):
        row, cols = cells[0], cells[1:]
        for col in cols:
            self._add(row, col, DASH, "", "", "not reported")

    def note(self, row, col, reported, src=""):
        """A judgement or a definition, not a number."""
        self._add(row, col, reported, "", src, "definition")

    def check(self, expected=None):
        keys = [(c["row"], c["column"]) for c in self.cells]
        assert len(keys) == len(set(keys)), "duplicate cell"
        assert expected is None or len(keys) == expected, (len(keys), expected)
        return self

    def counts(self):
        out = {}
        for c in self.cells:
            out[c["check"]] = out.get(c["check"], 0) + 1
        return out

    def path(self):
        return RESULTS / self.group / f"{self.name}.csv"

    def write(self):
        self.path().parent.mkdir(parents=True, exist_ok=True)
        with self.path().open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["row", "column", "value", "recomputed", "source", "check"])
            for c in self.cells:
                w.writerow([c["row"], c["column"], c["reported"], c["recomputed"], c["source"], c["check"]])

    def show(self, verbose=False):
        print(f"{self.name}: {self.title}")
        cols = list(dict.fromkeys(c["column"] for c in self.cells))
        width = max(len(c["row"]) for c in self.cells)
        if verbose:
            for c in self.cells:
                print(f"  {c['row']:<{width}} | {c['column']} | {c['reported']} | {c['recomputed']} | {c['check']} | {c['source']}")
        else:
            by = {(c["row"], c["column"]): c for c in self.cells}
            for row in dict.fromkeys(c["row"] for c in self.cells):
                cells = [f"{col}: {by[row, col]['reported']}" + ("  <-- DIFFERENT" if by[row, col]["check"] == "DIFFERENT" else "")
                         for col in cols if (row, col) in by]
                print(f"  {row:<{width}} | " + " | ".join(cells))
        n = self.counts()
        print("  " + ", ".join(f"{v} {k}" for k, v in n.items()) + f" ({len(self.cells)} cells)")
