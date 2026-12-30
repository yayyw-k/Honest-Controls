"""Rebuild the tables of the paper from the stored results.

    python -m experiments T05            one table
    python -m experiments all            every table, then the numbers in the text
    python -m experiments text           numbers that the paper gives only in its text
    python -m experiments T05 --verbose  every cell with its recomputed value and source file
    python -m experiments T05 --rerun    print the commands of the underlying experiments (nothing is started)
"""
import argparse
import sys

from .rerun import PREAMBLE, RERUN
from .tables import appendix_c as c, appendix_d as d, appendix_e as e, appendix_f as f, appendix_gh as gh, main as m, text as x

BUILD = {"T01": m.t01, "T02": m.t02, "T03": m.t03, "T04": m.t04, "T05": m.t05, "T06": c.t06, "T07": c.t07, "T08": c.t08,
         "T09": d.t09, "T10": d.t10, "T11": d.t11, "T12": d.t12, "T13": e.t13, "T14": e.t14, "T15": e.t15, "T16": e.t16,
         "T17": e.t17, "T18": e.t18, "T19": f.t19, "T20": e.t20, "T21": f.t21, "T22": f.t22, "T23": f.t23, "T24": gh.t24,
         "T25": f.t25, "T26": f.t26, "T27": gh.t27, "T28": gh.t28, "T29": gh.t29, "T30": e.t30, "T31": f.t31, "TEXT": x.text}


def main():
    p = argparse.ArgumentParser(prog="python -m experiments", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("table", help="T01 ... T31, text, or all")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--write", action="store_true", help="also write results/<group>/<table>.csv")
    a = p.parse_args()
    names = list(BUILD) if a.table.lower() == "all" else [a.table.upper()]
    if any(n not in BUILD for n in names):
        p.error("unknown table " + a.table)
    different = 0
    for n in names:
        if a.rerun:
            print(f"# {n}\n{PREAMBLE}{RERUN[n].strip()}\n")
            continue
        t = BUILD[n]()
        t.show(a.verbose)
        different += t.counts().get("DIFFERENT", 0)
        if a.write:
            t.write()
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
