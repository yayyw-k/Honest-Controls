# Flan-T5 injection

The runs with and without injection share one training file, so the code is kept once, in
[generators/flan_t5/](../../generators/flan_t5/). The conditions `aligned` and `unaligned` in `x3b.py` and `y3.py` are the
injected runs (T04, T22, T23, T31).
