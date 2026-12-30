"""Tables 13-18, 20 and 30: probes on reading EEG."""
from ..lib import Table, js, mean, pick, rows

RIDGE, MLP, KEY = "E/word_linear/", "E/word_mlp/", "F/key_probe/summary.json"
Z2 = "E/word_zuco2/"
SETTINGS = [("PCA4", "False", "Key"), ("PCA4", "True", "Key-r"), ("BART768", "False", "BART"), ("BART768", "True", "BART-r")]


def key_gate():
    return 100 * js(KEY)["results"]["0.003"]["word"]["eeg"]["mean"][1]


def mlp_gate(target, removed):
    g = [float(r["matched_top1"]) for r in rows(MLP + "sensitivity.csv") if r["target"] == target and r["nuisance_removed"] == removed]
    assert len(g) == 3
    return 100 * mean(g)


def t13():
    t = Table("T13", "E", "Word probes on reading EEG (ZuCo 1.0): within-sentence top-1 (%)")
    ridge, mlp, top1 = rows(RIDGE + "results.csv"), rows(MLP + "results.csv"), "within_sentence_top1"
    scores = {"eeg": ("EEG", "15.46 14.79 15.32 15.23 15.85 15.74 15.83 15.45"), "shuffle": ("Shuffle", "15.31 15.37 15.35 15.03 15.63 15.36 15.54 14.99"),
              "eye": ("Eye tracking", "16.12 14.57 16.84 18.29 16.78 15.25 17.53 19.12"),
              "length_position": ("Length + position", "20.72 15.81 21.78 16.25 22.78 16.87 29.25 16.87")}
    delta = "+0.15 −0.58 −0.03 +0.19 +0.22 +0.39 +0.29 +0.46".split()
    ci = ["[−0.85, 1.16]", "[−3.27, 2.25]", "[−0.37, 0.27]", "[−1.91, 2.33]", "[−1.68, 2.09]", "[−1.58, 2.50]", "[−0.81, 1.55]", "[−1.74, 2.62]"]
    gate = "99.9 – – – 82.8 99.9 96.3 99.1".split()
    r2 = {"eeg": ("Ridge R² (EEG)", "−0.125 −0.029 −0.040 −0.007"), "length_position": ("Ridge R² (Length + pos.)", "+0.051 −0.028 +0.097 −0.007")}
    for i in range(8):
        target, removed, name = SETTINGS[i % 4]
        linear, folder, table = i < 4, RIDGE if i < 4 else MLP, ridge if i < 4 else mlp
        col = ("Ridge / " if linear else "MLP / ") + name
        for inp, (row, v) in scores.items():
            g = [float(r[top1]) for r in table if r["input"] == inp and r["target"] == target and r["nuisance_removed"] == removed]
            assert len(g) == (1 if linear else 3)
            t.num(row, col, v.split()[i], 100 * mean(g), folder + "results.csv")
        c = [q for q in js(folder + "summary.json")["contrasts"]
             if q["target"] == target and str(q["nuisance_removed"]) == removed and q["contrast"] == "eeg-shuffle"][0]
        t.num("Δ (EEG − Shuffle)", col, delta[i], 100 * c["mean"][1], folder + "summary.json")
        t.ci("95% CI", col, ci[i], 100 * c["ci95"][0][1], 100 * c["ci95"][1][1], folder + "summary.json")
        if gate[i] == "–":
            t.dash("Gate (0.3% code)", col)
        else:
            t.num("Gate (0.3% code)", col, gate[i], key_gate() if linear else mlp_gate(target, removed), KEY if linear else MLP + "sensitivity.csv")
        for inp, (row, v) in r2.items():
            if linear:
                t.num(row, col, v.split()[i], pick(ridge, input=inp, target=target, nuisance_removed=removed)["r2"], RIDGE + "results.csv")
            else:
                t.dash(row, col)
    t.num("Caption", "chance (%)", "15.34", 100 * float(ridge[0]["within_chance"]), RIDGE + "results.csv")
    t.eq("Caption", "MLP seeds", "3", len({r["seed"] for r in mlp}), MLP + "results.csv")
    return t.check(74)


def t14():
    t = Table("T14", "E", "Probe sensitivity: recovery (%) of synthetic codes added to real EEG")
    f, g = "E/word_signflip/results.csv", "E/word_subject_aware/gate.csv"
    doses = ("0.3%", "1%", "3%")
    for row, v, value, src in (("Ridge / Key / raw", "99.9", key_gate(), KEY), ("MLP / Key / raw", "82.8", mlp_gate("PCA4", "False"), MLP + "sensitivity.csv"),
                               ("MLP / Key / res.", "99.9", mlp_gate("PCA4", "True"), MLP + "sensitivity.csv"),
                               ("MLP / BART / raw", "96.3", mlp_gate("BART768", "False"), MLP + "sensitivity.csv"),
                               ("MLP / BART / res.", "99.1", mlp_gate("BART768", "True"), MLP + "sensitivity.csv")):
        t.num("Linear / " + row, "0.3%", v, value, src)
        t.dash("Linear / " + row, "1%", "3%")
    y = rows(f)
    for row, probe, removed, v in (("Ridge / BART / raw", "ridge", "False", "15.3 15.3 15.3"), ("Ridge / BART / res.", "ridge", "True", "15.0 15.1 16.6"),
                                   ("MLP / BART / raw", "mlp", "False", "94.3 95.5 96.1"), ("MLP / BART / res.", "mlp", "True", "95.9 96.2 96.3")):
        for dose, rho, p in zip(doses, ("0.003", "0.01", "0.03"), v.split()):
            s = [float(r["top1"]) for r in y if r["condition"] == "code" and r["probe"] == probe and r["nuisance_removed"] == removed and r["rho"] == rho]
            assert len(s) == 3
            t.num("Sign-flip / " + row, dose, p, 100 * mean(s), f)
    for row, probe, removed, p in (("MLP / BART / raw", "shared_X4", "False", "72.8"), ("MLP / BART / res.", "shared_X4", "True", "86.9"),
                                   ("MLP+subj. / BART / raw", "subject_aware", "False", "85.5"), ("MLP+subj. / BART / res.", "subject_aware", "True", "92.6")):
        s = [float(r["val_top1"]) for r in rows(g) if r["probe"] == probe and r["nuisance_removed"] == removed]
        assert len(s) == 3
        t.num("Subject-specific (validation) / " + row, "0.3%", p, 100 * mean(s), g)
        t.dash("Subject-specific (validation) / " + row, "1%", "3%")
    t.num("Caption", "chance (%)", "15.3", 100 * float(y[0]["chance"]), f)
    return t.check(40)


def t15():
    t = Table("T15", "E", "Template probe sensitivity by reading task: matched − shuffled top-1 (pp) after a waveform injection")
    f5, new = "E/template_injection/contrasts.csv", "E/template_injection_NR_TSR/"
    label = "E/template_label_null/{}_contrasts.csv"
    doses = {"0 (natural)": "0.0", "0.1%": "0.001", "0.3%": "0.003", "1%": "0.01", "3%": "0.03"}
    # row, kind (None: deconvolved path), file with the injected doses, file with the natural dose, reported values
    for row, kind, f, f0, v in (
            ("SR / Shared / raw", "shared", f5, f5, "+0.08 [−0.60, 0.90]|+1.87* [0.84, 3.06]|+3.22* [1.98, 4.58]|+9.65* [7.27, 12.15]|+26.38* [22.28, 30.54]"),
            ("SR / Shared / dec.", None, label.format("SR"), label.format("SR"), "+0.14 [−0.60, 1.02]|+1.12* [0.22, 2.16]|+2.27* [1.13, 3.52]|+7.51* [5.26, 9.98]|"),
            ("SR / Reader-specific / raw", "subject_specific", f5, f5, "|+0.05 [−0.66, 0.87]|+0.08 [−0.62, 0.90]|+0.13 [−0.55, 0.93]|+0.14 [−0.53, 0.88]"),
            ("TSR / Shared / raw", "shared", new + "raw_TSR/contrasts.csv", new + "raw_TSR/contrasts.csv",
             "+0.22 [−0.96, 1.70]|+2.70* [0.77, 4.96]|+4.62* [2.10, 7.79]|+11.56* [7.54, 16.36]|+28.06* [21.40, 35.31]"),
            ("NR / Shared / dec.", None, new + "dec_NR/contrasts.csv", label.format("NR"), "−0.12 [−1.18, 1.23]|+1.43 [−0.05, 3.30]|+2.32* [0.52, 4.47]|+6.87* [3.57, 10.96]|"),
            ("TSR / Shared / dec.", None, new + "dec_TSR/contrasts.csv", label.format("TSR"), "+0.75 [−0.64, 2.59]|+1.69 [−0.02, 3.69]|+3.04* [0.97, 5.51]|+8.75* [4.99, 13.11]|")):
        for (dose, rho), s in zip(doses.items(), v.split("|")):
            if not s:
                t.dash(row, dose + " Δ", dose + " 95% CI")
                continue
            d, ci = s.split(" ", 1)
            g = f0 if rho == "0.0" else f
            x = pick(rows(g), rho=rho, metric="top1") if kind is None else pick(rows(g), kind="natural" if rho == "0.0" else kind, rho=rho)
            assert d.endswith("*") == (float(x["ci_low"]) > 0 or float(x["ci_high"]) < 0), (row, dose)
            t.num(row, dose + " Δ", d, 100 * float(x["mean"]), g)
            t.ci(row, dose + " 95% CI", ci, 100 * float(x["ci_low"]), 100 * float(x["ci_high"]), g)
    return t.check(60)


def t16():
    t = Table("T16", "E", "Information per word (bits) from the cross-participant template probe")
    floor = {"SR": ("+0.0079*", "[0.0040, 0.0121]"), "NR": ("−0.0013", "[−0.0063, 0.0040]")}
    null = {"SR": ("+0.0017", "[−0.0046, 0.0080]"), "NR": ("−0.0016", "[−0.0117, 0.0088]"), "TSR": ("+0.0118", "[−0.0037, 0.0266]")}
    eye = {"SR": ("0.704", "[0.600, 0.809]"), "NR": ("0.673", "[0.551, 0.770]"), "TSR": ("0.666", "[0.567, 0.779]")}
    for task in ("SR", "NR", "TSR"):
        if task in floor:
            f = f"E/template_floor/{task}/results.csv"
            x = pick(rows(f), condition="raw_shuffle", metric="bits")
            t.num(task, "EEG, shuffle floor", floor[task][0], x["observed_minus_null"], f)
            t.ci(task, "EEG, shuffle floor 95% CI", floor[task][1], x["ci_low"], x["ci_high"], f)
        else:
            t.dash(task, "EEG, shuffle floor", "EEG, shuffle floor 95% CI")
        f = f"E/template_label_null/{task}_contrasts.csv"
        x = pick(rows(f), rho="0.0", metric="bits")
        t.num(task, "EEG, LP null", null[task][0], x["mean"], f)
        t.ci(task, "EEG, LP null 95% CI", null[task][1], x["ci_low"], x["ci_high"], f)
        f = f"E/template_bits/{task}/summary.json"
        x = [r for r in js(f)["rows"] if r["condition"] == "eye_tracking"][0]
        t.num(task, "Eye tracking", eye[task][0], x["bits"], f)
        t.ci(task, "Eye tracking 95% CI", eye[task][1], *x["ci95_conditional"], f)
    return t.check(18)


def t17():
    t = Table("T17", "E", "Cross-participant template probe by task: top-1 (%) among 64 candidate words")
    for task, path, obs, floor, d, ci, lp, lp_ci in (
            ("SR", "raw", "1.69", "1.61", "+0.08", "[−0.60, 0.90]", None, None), ("SR", "dec.", "1.72", "1.55", "+0.16", "[−0.26, 0.55]", "+0.14", "[−0.60, 1.02]"),
            ("NR", "raw", "1.48", "1.53", "−0.05", "[−0.71, 0.63]", None, None), ("NR", "dec.", "1.56", "1.55", "+0.01", "[−0.66, 0.76]", "−0.12", "[−1.18, 1.23]"),
            ("TSR", "raw", "1.80", "1.57", "+0.22", "[−0.96, 1.70]", None, None), ("TSR", "dec.", "2.27", "1.68", "+0.59", "[−0.30, 1.54]", "+0.75", "[−0.64, 2.59]")):
        f = "E/template_tsr/results.csv" if task == "TSR" else f"E/template_floor/{task}/results.csv"
        x = pick(rows(f), condition="raw_shuffle" if path == "raw" else "post_deconv_shuffle", metric="top1")
        row = f"{task} / {path}"
        t.num(row, "Observed (%)", obs, 100 * float(x["observed"]), f)
        t.num(row, "Floor (%)", floor, 100 * float(x["null_mean"]), f)
        t.num(row, "Obs. − floor (pp)", d, 100 * float(x["observed_minus_null"]), f)
        lo, hi = x["ci_low"], x["ci_high"]
        if row in ("SR / raw", "TSR / raw"):  # item-level scores exist for these rows only, so their intervals also resample word types
            f = "E/template_injection/contrasts.csv" if task == "SR" else "E/template_injection_NR_TSR/raw_TSR/contrasts.csv"
            y = pick(rows(f), kind="natural", rho="0.0")
            assert abs(float(y["mean"]) - float(x["observed_minus_null"])) < 1e-9
            lo, hi = y["ci_low"], y["ci_high"]
        t.ci(row, "Obs. − floor 95% CI", ci, 100 * float(lo), 100 * float(hi), f)
        if lp is None:
            t.dash(row, "Obs. − LP null (pp)", "Obs. − LP null 95% CI")
            continue
        f = f"E/template_label_null/{task}_contrasts.csv"
        x = pick(rows(f), rho="0.0", metric="top1")
        t.num(row, "Obs. − LP null (pp)", lp, 100 * float(x["mean"]), f)
        t.ci(row, "Obs. − LP null 95% CI", lp_ci, 100 * float(x["ci_low"]), 100 * float(x["ci_high"]), f)
    t.eq("Caption", "candidate words", "64", js("E/template_tsr/design.json")["candidates"], "E/template_tsr/design.json")
    t.num("Caption", "chance (%)", "1.56", 100 * js("E/template_tsr/summary.json")["chance"], "E/template_tsr/summary.json")
    return t.check(38)


def t18():
    t = Table("T18", "E", "ZuCo 2.0 (natural reading) replication: within-sentence top-1 (%) on the BART target")
    res, con, sen = rows(Z2 + "results.csv"), rows(Z2 + "contrasts.csv"), rows(Z2 + "sensitivity.csv")
    scores = {"EEG": ("eeg", "15.16 15.49 15.82 14.91"), "Shuffle": ("shuffle", "15.28 14.28 15.03 14.64"), "Length + position": ("length_position", "23.86 17.26 33.74 17.15")}
    delta = "−0.12 +1.22 +0.78 +0.27".split()
    ci = ["[−0.66, 0.41]", "[−1.08, 3.70]", "[−0.33, 2.02]", "[−1.60, 2.20]"]
    gate, flip = "92.3 97.9 93.3 98.1".split(), "−0.3 +1.6 +77.9 +78.1".split()
    for i, (probe, resid) in enumerate((("ridge", "False"), ("ridge", "True"), ("mlp", "False"), ("mlp", "True"))):
        col = ("Ridge" if probe == "ridge" else "MLP") + (" / res." if resid == "True" else " / raw")
        for row, (inp, v) in scores.items():
            t.num(row, col, v.split()[i], 100 * mean(float(r["top1"]) for r in res if r["input"] == inp and r["probe"] == probe and r["resid"] == resid), Z2 + "results.csv")
        x = pick(con, contrast="eeg-shuffle", probe=probe, resid=resid)
        t.num("Δ (EEG − Shuffle)", col, delta[i], 100 * float(x["mean"]), Z2 + "contrasts.csv")
        t.ci("95% CI", col, ci[i], 100 * float(x["ci_low"]), 100 * float(x["ci_high"]), Z2 + "contrasts.csv")
        for row, code, key, v in (("Gate (linear 0.3%)", "linear", "eeg_top1", gate[i]), ("Sign-flip gap, 3% (pp)", "S", "gap", flip[i])):
            t.num(row, col, v, 100 * mean(float(r[key]) for r in sen if r["code"] == code and r["probe"] == probe and r["resid"] == resid), Z2 + "sensitivity.csv")
    t.num("Caption", "chance (%)", "15.27", 100 * float(res[0]["chance"]), Z2 + "results.csv")
    return t.check(29)


def t20():
    t = Table("T20", "E", "Training-set size and the word probe, top-1 (%), means over 3 repeats")
    f = "E/scaling/summary.json"
    data = js(f)["rows"]
    cols = (("EEG", "real", 0, "top1"), ("Shuffled test", "test_shuffled", 0, "top1"), ("Shuffled train", "train_shuffled", 0, "top1"),
            ("Prior", "real", 0, "prior_top1"), ("Injected 0.1%", "injected", 0.001, "top1"), ("Injected 1%", "injected", 0.01, "top1"))
    for frac, row, v in ((0.1, "10%", "16.87 16.72 16.79 18.62 18.08 28.90"), (0.25, "25%", "16.82 16.81 16.38 18.41 19.55 38.54"),
                         (0.5, "50%", "17.01 17.13 16.86 18.46 23.19 53.81"), (1.0, "100%", "17.55 17.53 17.63 18.47 31.79 72.49")):
        for (col, cond, rho, key), p in zip(cols, v.split()):
            x = [r for r in data if r["fraction"] == frac and r["condition"] == cond and r["rho"] == rho]
            assert len(x) == 1
            t.num(row, col, p, 100 * x[0][key], f)
    return t.check(24)


def t30():
    t = Table("T30", "E", "Ocular channel removal")
    O, N = "E/ocular/", "E/ocular_random/"
    spec = {"SR": ("5.16 6.13 2.72 9.46 1.30", "1.93 2.64 1.12 9.46 0.91 20/20", "9.56±0.05 1.24±0.09", "165.4 142.4 135.9 33.31 628", "8.83", "2.87‡ 4.11‡ 1.63‡"),
            "NR": ("3.60 6.47 1.44 7.98 −0.28", "0.09 2.25 0.17 8.07 −0.22 11/20", "7.91±0.07 −0.21±0.11", "131.3 133.8 126.0 28.28 582", "7.60", "0.95‡ 4.21‡ 0.96‡"),
            "TSR": ("4.95 5.72 2.80 11.18 1.32", "3.04 3.74 1.39 11.00 0.85 20/20", "11.11±0.07 1.21±0.12", "83.9 75.1 96.0 32.13 468", "10.30", "3.76‡ 5.04‡ 2.62‡")}
    R2, TOP, BITS, MORE = ("R² Length (×0.001)", "R² Frequency (×0.001)", "R² Surprisal (×0.001)"), "Top-1 (%)", "Bits (×0.001)", "Random > ocular"
    for task, (full, ocular, random, eye, chance, one) in spec.items():
        draws = [js(f"{N}{task}/rep_{i:02d}/summary.json")["xword"]["EEG"] for i in range(20)]
        for row, removed, kind, v in (("All", 0, "EEG", full), ("− 20 ocular", 20, "EEG", ocular), ("Eye tracking", 0, "ET", eye)):
            f, row, v = f"{O}frp_deconv_{task}_eye{removed}.json", f"{task} / {row}", v.split()
            d = js(f)
            for col, key, p in zip(R2, ("length", "zipf", "surprisal"), v):
                t.num(row, col, p, 1000 * d["word"][key][kind], f)
            t.num(row, TOP, v[3], 100 * d["xword"][kind]["top1"], f)
            t.num(row, BITS, v[4], 1000 * d["xword"][kind]["bits_per_word"], f)
            if removed:
                more = sum(x["bits_per_word"] > d["xword"]["EEG"]["bits_per_word"] for x in draws)
                t.eq(row, MORE, v[5], f"{more}/20", N + task)
            else:
                t.dash(row, MORE)
        row, (top, bits) = f"{task} / − 20 random", random.split()
        f = f"{O}frp_deconv_{task}_eye-20.json"  # R² is stored for one random set only, not for the 20 sets
        for col, key, p in zip(R2, ("length", "zipf", "surprisal"), one.split()):
            t.num(row, col, p, 1000 * js(f)["word"][key]["EEG"], f)
        t.pm(row, TOP, top, [100 * x["top1"] for x in draws], N + task)
        t.pm(row, BITS, bits, [1000 * x["bits_per_word"] for x in draws], N + task)
        t.dash(row, MORE)
        f = f"{O}frp_deconv_{task}_eye0.json"
        t.num("Caption", f"chance {task} (%)", chance, 100 * js(f)["xword"]["EEG"]["chance1"], f)
    t.eq("Caption", "channels removed", "20", js(O + "frp_deconv_SR_eye20.json")["args"]["drop_eye"], O + "frp_deconv_SR_eye20.json")
    t.eq("Caption", "random channel sets", "20", js(N + "summary.json")["SR"]["n_draws"], N + "summary.json")
    return t.check(77)
