# Tables

`python -m experiments T05` prints a table and compares every cell with the reported value. The exit code is 1 if a cell
differs. `--verbose` adds the unrounded value and the source file, `--rerun` prints the commands of the experiments, and
`--write` rewrites the table's CSV file in `results/`.

Cell states:

- **match**: the recomputed value rounds to the reported one.
- **definition**: a classification that follows from the design, not from a number.
- **not reported**: the table shows a dash.
- **PENDING**: not settled; do not cite.
- **DIFFERENT**: a mismatch.

Each value is rounded once, from the unrounded number, half up.
