"""Tables 6-8: the SpikeGPT-based generator."""
import re

from ..lib import Table, js, pick, rows
from .main import CROSSED, EE, X5, crossed, spikegpt_top1

NOISE = "C/spikegpt_noise_training/"


def t06():
    t = Table("T06", "C", "SpikeGPT-based generator, all metrics")
    f = X5 + "summary.json"
    q, top = js(f)["results"], spikegpt_top1()
    metrics = list(zip(("BLEU-1", "BLEU-2", "ROUGE1-F", "WER"), ("BLEU-1", "BLEU-2", "ROUGE-1", "WER")))
    spec = {
        "False": {"EEG": "7.61 3.07 11.19 97.95", "Shuffle": "7.44 2.93 11.02 98.26", "Noise": "0.32 0.13 3.12 98.72", "Δ": "+0.17 +0.13 +0.17 −0.30",
                  "95% CI": "[−0.53, 0.88] [−0.27, 0.52] [−0.50, 0.85] [−1.36, 0.73]"},
        "True": {"EEG": "24.91 10.77 27.10 84.00", "Shuffle": "24.69 10.62 26.91 84.29", "Noise": "20.98 8.92 23.54 86.76", "Δ": "+0.22 +0.14 +0.19 −0.30",
                 "95% CI": "[−0.37, 0.81] [−0.30, 0.56] [−0.32, 0.69] [−0.76, 0.16]"}}
    keys = {"EEG": "eeg", "Shuffle": "shuffle_mean", "Noise": "noise", "Δ": "mean_delta", "95% CI": "conditional_subject_reference_ci95"}
    for tf, name in (("False", "Free"), ("True", "TF")):
        for kind, key in keys.items():
            row = f"1,061 / {name} / {kind}"
            for (m, col), v in zip(metrics, re.findall(r"\[.*?\]|\S+", spec[tf][kind])):
                if kind != "95% CI":
                    t.num(row, col, v, q[tf][m][key], f)
                elif tf == "False" and m == "BLEU-1":
                    t.ci(row, col, v, *crossed("SpikeGPT", "EEG - Shuffle(20 maps)"), CROSSED)
                else:
                    t.ci(row, col, v, *q[tf][m][key], f)
            if tf == "True":
                t.dash(row, "Top-1 (%)")
            elif kind == "Δ":
                t.num(row, "Top-1 (%)", "+0.07", top["eeg"] - top["shuffle"], EE + "items.csv")
            elif kind == "95% CI":
                t.ci(row, "Top-1 (%)", "[−0.63, 0.92]", *crossed("SpikeGPT", "EEG - Shuffle(20 maps)", "Top-1"), CROSSED)
            else:
                t.num(row, "Top-1 (%)", {"EEG": "0.48", "Shuffle": "0.42", "Noise": "1.22"}[kind], top[kind.lower()], EE + "items.csv")
    full = {("OFF", "EEG"): "6.96 2.83 11.50 97.79", ("OFF", "Noise"): "0.39 0.15 3.68 98.55",
            ("ON", "EEG"): "25.51 11.36 27.97 83.64", ("ON", "Noise"): "21.11 9.20 23.90 86.57"}
    for (tf, kind), v in full.items():
        g = f"{EE}{kind.lower()}_TF_{tf}_metrics.json"
        row = f"1,421 / {'TF' if tf == 'ON' else 'Free'} / {kind}"
        for (m, col), p in zip(metrics, v.split()):
            t.num(row, col, p, full_metric(js(g), m), g)
        t.dash(row, "Top-1 (%)")
    t.eq("Caption", "eligible queries", "1,061", js(EE + "matched_design.json")["eligible"], EE + "matched_design.json")
    t.eq("Caption", "test queries", "1,421", js(EE + "matched_design.json")["n"], EE + "matched_design.json")
    t.num("Caption", "SD over donor maps (BLEU-1, free)", "0.07", q["False"]["BLEU-1"]["map_sd"], f)
    t.eq("Caption", "donor maps", "20", js(f)["margin_decision"]["n_maps"], f)
    n = js(X5 + "bootstrap_design.json")["n_normalized_references"]
    t.eq("Caption", "reference sentences", "103", n, X5 + "bootstrap_design.json")
    t.num("Caption", "chance (%)", "0.97", 100 / n, X5 + "bootstrap_design.json")
    return t.check(76)


def full_metric(stored, name):
    """The value on all 1,421 test queries."""
    found = {}

    def walk(x, path=""):
        for k, v in x.items():
            walk(v, path + k + ".") if isinstance(v, dict) else found.__setitem__(path + k, v)

    walk(stored)
    hit = [k for k in found if k.split(".")[-1] == name]
    return found[hit[0] if len(hit) == 1 else next(k for k in hit if "full" in k or "all" in k)]


def t07():
    t = Table("T07", "C", "Noise retraining: the same generator trained on EEG or on Gaussian noise only")
    f = NOISE + "results.csv"
    y = rows(f)
    free, tf = ["BLEU-1", "BLEU-2", "BLEU-4", "ROUGE1-F", "WER"], ["BLEU-1", "ROUGE1-F", "WER"]
    for row, cell, a, b in (
            ("EEG / EEG", "train-eeg_test-eeg", "7.61 3.07 0.50 11.19 97.95", "24.91 27.10 84.00"),
            ("EEG / Noise", "train-eeg_test-noise", "0.39 0.16 0.01 3.38 98.99", "21.45 24.13 86.16"),
            ("EEG / Noise (as in T06)", "eeg_oldnoise", "0.32 0.13 0.01 3.12 98.72", "20.98 23.54 86.76"),
            ("Noise 1 / EEG", "train-noise312_test-eeg", "9.22 3.36 0.42 12.62 96.92", "24.79 27.29 84.37"),
            ("Noise 1 / Noise", "train-noise312_test-noise", "7.27 2.67 0.51 12.19 96.08", "25.13 27.61 84.04"),
            ("Noise 2 / EEG", "train-noise42_test-eeg", "6.81 2.67 0.45 11.78 96.95", "25.37 28.41 82.91"),
            ("Noise 2 / Noise", "train-noise42_test-noise", "9.09 3.59 0.54 12.83 98.40", "25.59 28.56 82.93")):
        for flag, name, ms, v in (("False", "Free", free, a), ("True", "TF", tf, b)):
            x = pick(y, cell=cell, teacher_forcing=flag)
            assert x["n"] == "1061"
            for m, p in zip(ms, v.split()):
                t.num("Train / test = " + row, f"{name} / {m}", p, x[m], f)
    t.eq("Caption", "noise training runs", "2", len({r["cell"].split("_")[0] for r in y if "train-noise" in r["cell"]}), f)
    return t.check(57)


def t08():
    t = Table("T08", "C", "Noise retraining contrasts (X→Y: trained on X, tested on Y)")
    f = NOISE + "contrasts.csv"
    y = rows(f)
    names = {"c1": ("c1_noiseTrain_noiseTest_minus_eegTrain_eegTest", "N→N − E→E"), "c2": ("c2_noiseTrain_noiseTest_minus_eegTrain_noiseTest", "N→N − E→N"),
             "c3": ("c3_noiseTrain_eegTest_minus_noiseTrain_noiseTest", "N→E − N→N")}
    for line in SPEC8.strip().splitlines():
        c, tf, metric, d1, ci1, d2, ci2 = [x.strip() for x in line.split("|")]
        contrast, label = names[c]
        row = f"{label} / {tf} / {metric}"
        for run, seed, d, ci in (("Run 1", "312", d1, ci1), ("Run 2", "42", d2, ci2)):
            x = pick(y, noise_seed=seed, teacher_forcing=str(tf == "TF"), contrast=contrast, metric=metric)
            t.num(row, run + " Δ", d, x["mean"], f)
            t.ci(row, run + " 95% CI", ci, x["ci_low"], x["ci_high"], f)
    t.eq("Caption", "noise training runs", "2", len({r["noise_seed"] for r in y}), f)
    return t.check(73)


SPEC8 = """
c1 | Free | BLEU-1 | −0.34 | [−1.55, 0.73] | +1.48 | [0.36, 2.57]
c1 | Free | ROUGE1-F | +1.00 | [−0.03, 2.00] | +1.64 | [0.77, 2.58]
c1 | Free | WER | −1.87 | [−3.30, −0.42] | +0.45 | [−0.99, 1.97]
c1 | TF | BLEU-1 | +0.22 | [−0.79, 1.15] | +0.68 | [−0.28, 1.67]
c1 | TF | ROUGE1-F | +0.51 | [−0.58, 1.50] | +1.47 | [0.36, 2.61]
c1 | TF | WER | +0.04 | [−0.84, 0.95] | −1.06 | [−2.05, −0.09]
c2 | Free | BLEU-1 | +6.88 | [5.80, 8.01] | +8.70 | [7.27, 10.20]
c2 | Free | ROUGE1-F | +8.82 | [7.29, 10.49] | +9.45 | [7.76, 11.28]
c2 | Free | WER | −2.92 | [−4.42, −1.32] | −0.59 | [−2.34, 1.24]
c2 | TF | BLEU-1 | +3.68 | [1.91, 5.59] | +4.14 | [2.41, 6.09]
c2 | TF | ROUGE1-F | +3.47 | [1.86, 5.10] | +4.43 | [2.81, 6.08]
c2 | TF | WER | −2.13 | [−3.57, −0.79] | −3.23 | [−4.53, −2.01]
c3 | Free | BLEU-1 | +1.95 | [0.83, 3.14] | −2.28 | [−3.52, −1.12]
c3 | Free | ROUGE1-F | +0.42 | [−0.74, 1.60] | −1.05 | [−1.99, −0.12]
c3 | Free | WER | +0.84 | [−0.57, 2.23] | −1.45 | [−2.98, 0.11]
c3 | TF | BLEU-1 | −0.34 | [−1.17, 0.43] | −0.22 | [−0.86, 0.43]
c3 | TF | ROUGE1-F | −0.32 | [−1.16, 0.52] | −0.15 | [−0.85, 0.55]
c3 | TF | WER | +0.33 | [−0.35, 1.00] | −0.02 | [−0.61, 0.55]
"""
