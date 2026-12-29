"""Tables 1-5 (main text)."""
from ..lib import LATER_SEEDS, SEEDS, Table, gate_dose, js, mean, pick, rows

X5 = "C/spikegpt_maps20/"
EE = "C/spikegpt_shared/"
BART = "F/bart_adapter/"
FLAN = "F/flan_routes/"
BT = "F/braintranslator/results_extended_30ep/"
SUB = "F/substitution/"
NOISE = "C/spikegpt_noise_training/"
CROSSED = "Main/crossed_ci.csv"


def spikegpt_top1():
    """Sentence-retrieval top-1 (%) per input; shuffle is the mean over the 20 donor maps."""
    by = {}
    for r in rows(EE + "items.csv"):
        by.setdefault(r["input"], []).append(float(r["top1"]))
    top = {k: 100 * mean(v) for k, v in by.items()}
    maps = [v for k, v in top.items() if k.startswith("shuffle_")]
    assert len(maps) == 20
    return dict(eeg=top["eeg"], noise=top["noise"], shuffle=mean(maps))


def crossed(family, contrast, metric="BLEU-1"):
    r = pick(rows(CROSSED), family=family, contrast=contrast, metric=metric)
    return r["ci_low"], r["ci_high"]


def runs(folder, mode, seeds=SEEDS):
    return [js(f"{folder}{mode}_seed{s}/metrics.json") for s in seeds]


def bart_runs(mode):
    """All ten training seeds of the BART adapter."""
    return runs(BART + "final/", mode) + runs(BART + "later_seeds/", mode, LATER_SEEDS)


def t01():
    t = Table("T01", "Main", "Generators on EEG and on control inputs: input substituted at test time, or a separate model per input")
    S, R = "Substitution / ", "Retraining / "
    top = spikegpt_top1()
    q = js(X5 + "summary.json")["results"]["False"]["BLEU-1"]
    ee = js(EE + "summary.json")["primary_bleu1_delta_pp"]
    for name, bleu, top1, k, b in (("EEG", "7.61", "0.48", "eeg", "eeg"), ("Shuffle", "7.44", "0.42", "shuffle", "shuffle_mean"),
                                   ("Noise", "0.32", "1.22", "noise", "noise")):
        row = S + "SpikeGPT / " + name
        t.num(row, "BLEU-1", bleu, q[b], X5 + "summary.json")
        t.num(row, "Top-1 (%)", top1, top[k], EE + "items.csv")
        t.dash(row, "Rank")
        if k == "eeg":
            t.dash(row, "Δ BLEU-1", "95% CI")
        elif k == "shuffle":
            t.num(row, "Δ BLEU-1", "+0.17", q["mean_delta"], X5 + "summary.json")
            t.ci(row, "95% CI", "[−0.53, 0.88]", *crossed("SpikeGPT", "EEG - Shuffle(20 maps)"), CROSSED)
        else:
            t.num(row, "Δ BLEU-1", "+7.29*", ee["real_minus_noise"], EE + "summary.json")
            t.ci(row, "95% CI", "[5.92, 8.77]", *crossed("SpikeGPT", "EEG - Noise"), CROSSED)

    def family(label, load, spec, rank, src, contrasts):
        """spec rows: input name, mode, BLEU-1, top-1, rank, delta, CI. contrasts: family name in crossed_ci.csv."""
        eeg = mean(r["bleu1"] for r in load("eeg"))
        for name, mode, bleu, top1, rk, delta, ci in spec:
            row, runs_ = f"{label} / {name}", load(mode)
            t.num(row, "BLEU-1", bleu, mean(r["bleu1"] for r in runs_), src)
            t.num(row, "Top-1 (%)", top1, 100 * mean(r["retrieval_top1"] for r in runs_), src)
            t.num(row, "Rank", rk, mean(r[rank] for r in runs_), src)
            if delta is None:
                t.dash(row, "Δ BLEU-1", "95% CI")
                continue
            t.num(row, "Δ BLEU-1", delta, eeg - mean(r["bleu1"] for r in runs_), src)
            t.ci(row, "95% CI", ci, *crossed(contrasts, f"EEG - {name}"), CROSSED)

    stored = [r for r in rows(FLAN + "results.csv") if r["route"] == "natural"]

    def flan(mode):
        out = [dict(bleu1=float(r["bleu1"]), retrieval_top1=float(r["retrieval_top1"]), retrieval_mean_rank=float(r["mean_rank"]))
               for r in stored if r["mode"] == mode]
        assert len(out) == 5
        return out

    # One model trained on EEG; the other inputs are given at test time only. The EEG rows are the EEG runs of the lower part.
    def replaced(folder, seeds, eeg):
        return lambda mode: eeg(mode) if mode == "eeg" else runs(SUB + folder, mode, seeds)

    replay = js(SUB + "replay_check.json")
    assert all(g["ok"] and g["rows_different"] == 0 for f in replay.values() for g in f.values())
    family(S + "BART", replaced("bart/", SEEDS + LATER_SEEDS, bart_runs), [
        ("EEG", "eeg", "14.09", "2.13", "25.48", None, None),
        ("Shuffle", "shuffle", "14.02", "2.43", "25.67", "+0.07", "[−0.26, 0.42]"),
        ("Noise", "noise", "14.62", "2.14", "25.27", "−0.52", "[−1.12, 0.11]"),
    ], "retrieval_mean_rank", SUB + "bart/*/metrics.json", "BART, substitution")
    family(S + "Flan-T5", replaced("flan_t5/", SEEDS, flan), [
        ("EEG", "eeg", "13.49", "2.04", "25.80", None, None),
        ("Shuffle", "shuffle", "13.42", "2.08", "25.85", "+0.08", "[−0.39, 0.54]"),
        ("Noise", "noise", "13.07", "2.10", "25.82", "+0.42", "[−0.39, 1.29]"),
    ], "retrieval_mean_rank", SUB + "flan_t5/*/metrics.json", "Flan-T5, substitution")
    family(S + "BrainTranslator", replaced("braintranslator/", SEEDS, lambda m: runs(BT, m)), [
        ("EEG", "eeg", "7.67", "2.05", "21.45", None, None),
        ("Shuffle", "shuffle", "7.77", "2.21", "21.30", "−0.10", "[−0.50, 0.15]"),
        ("Noise", "noise", "7.69", "2.10", "21.46", "−0.03", "[−0.62, 0.56]"),
    ], "mean_rank", SUB + "braintranslator/*/metrics.json", "BrainTranslator, substitution")

    f, g, row = NOISE + "results.csv", NOISE + "contrasts.csv", R + "SpikeGPT / EEG"
    t.num(row, "BLEU-1", "7.61", pick(rows(f), cell="train-eeg_test-eeg", teacher_forcing="False")["BLEU-1"], f)
    t.num(row, "Top-1 (%)", "0.48", top["eeg"], EE + "items.csv")
    t.dash(row, "Rank", "Δ BLEU-1", "95% CI")
    for name, seed, bleu, delta, ci in (("Noise, run 1", "312", "7.27", "+0.34", "[−0.73, 1.55]"), ("Noise, run 2", "42", "9.09", "−1.48*", "[−2.57, −0.36]")):
        row = R + "SpikeGPT / " + name
        x = pick(rows(g), noise_seed=seed, teacher_forcing="False", contrast="c1_noiseTrain_noiseTest_minus_eegTrain_eegTest", metric="BLEU-1")
        t.num(row, "BLEU-1", bleu, pick(rows(f), cell=f"train-noise{seed}_test-noise", teacher_forcing="False")["BLEU-1"], f)
        t.dash(row, "Top-1 (%)", "Rank")
        t.num(row, "Δ BLEU-1", delta, -float(x["mean"]), g)  # stored as noise - EEG
        t.ci(row, "95% CI", ci, -float(x["ci_high"]), -float(x["ci_low"]), g)

    family(R + "BART", bart_runs, [
        ("EEG", "eeg", "14.09", "2.13", "25.48", None, None),
        ("Shuffle", "shuffle", "13.36", "1.85", "25.64", "+0.73", "[−0.30, 2.09]"),
        ("Noise", "noise", "14.01", "2.43", "25.09", "+0.08", "[−1.15, 1.55]"),
        ("Length only", "zero_length", "15.46", "3.65", "22.82", "−1.36", "[−2.81, 0.06]"),
        ("Eye tracking", "eye", "15.53", "4.30", "22.83", "−1.43*", "[−2.71, −0.26]"),
    ], "retrieval_mean_rank", BART + "{final,later_seeds}/*/metrics.json", "BART, ten seeds")

    family(R + "Flan-T5", flan, [
        ("EEG", "eeg", "13.49", "2.04", "25.80", None, None),
        ("Shuffle", "shuffle", "14.41", "1.93", "25.93", "−0.92", "[−2.60, 0.67]"),
        ("Noise", "noise", "11.97", "2.39", "25.50", "+1.52*", "[0.44, 2.50]"),
        ("Length only", "zero_length", "12.19", "1.96", "26.01", "+1.30", "[−2.03, 6.24]"),
        ("Eye tracking", "eye", "14.59", "2.36", "25.60", "−1.10", "[−3.16, 0.90]"),
    ], "retrieval_mean_rank", FLAN + "results.csv", "Flan-T5")

    family(R + "BrainTranslator", lambda m: runs(BT, m), [
        ("EEG", "eeg", "7.67", "2.05", "21.45", None, None),
        ("Shuffle", "shuffle", "6.73", "2.20", "21.04", "+0.93", "[−2.22, 4.71]"),
        ("Noise", "noise", "8.37", "2.05", "21.10", "−0.70", "[−2.44, 1.44]"),
        ("Eye tracking", "eye", "7.94", "2.39", "21.15", "−0.27", "[−2.22, 1.55]"),
    ], "mean_rank", BT + "*/metrics.json", "BrainTranslator")

    t.eq("Design / SpikeGPT", "queries", "1,061", js(EE + "matched_design.json")["eligible"], EE + "matched_design.json")
    t.eq("Design / SpikeGPT", "candidates", "103", js(X5 + "bootstrap_design.json")["n_normalized_references"], X5 + "bootstrap_design.json")
    t.eq("Design / SpikeGPT", "checkpoints", "1", len(js(EE + "source_hashes.json")), EE + "source_hashes.json")
    for label, m, cand, n, k, seeds, src in (("BART", bart_runs("eeg"), "retrieval_candidates", "602", "51", "10", BART),
                                             ("BrainTranslator", runs(BT, "eeg"), "candidates", "371", "40", "5", BT)):
        t.eq("Design / " + label, "queries", n, m[0]["test_samples"], src)
        t.eq("Design / " + label, "candidates", k, m[0][cand], src)
        t.eq("Design / " + label, "seeds", seeds, len({r["seed"] for r in m}), src)
    items = rows(FLAN + "items.csv")
    first = [r for r in items if r["seed"] == "42" and r["input"] == "eeg"]
    t.eq("Design / Flan-T5", "queries", "602", len(first), FLAN + "items.csv")
    t.eq("Design / Flan-T5", "candidates", "51", len({r["sentence"] for r in first}), FLAN + "items.csv")
    t.eq("Design / Flan-T5", "seeds", "5", len({r["seed"] for r in items}), FLAN + "items.csv")
    return t.check(157)


def t02():
    t = Table("T02", "Main", "Controls against the three requirements")
    marks = {"Noise at test time": "×✓✓", "Shuffle → subtract": "✓✓×", "Deconvolve → shuffle": "✓✓?", "Matched shuffle": "✓✓∼",
             "Subtract → shuffle": "✓✓∼", "Nested comparison": "✓✓✓", "Label permutation": "✓✓✓"}
    for row, m in marks.items():
        for col, mark in zip(("R1", "R2", "R3"), m):
            t.note(row, col, mark, "follows from the definition of the control")
    q = js(X5 + "summary.json")["results"]["False"]["BLEU-1"]
    t.num("Noise at test time", "BLEU-1 ratio EEG / noise", "24", q["eeg"] / q["noise"], X5 + "summary.json")
    f = "D/listening_templates/P1/fwd/extended/summary.json"
    p = js(f)["all"]
    t.num("Shuffle → subtract", "noise − prediction scores (%)", "41.2", 100 * p["controls"]["noise_minus_prediction_subject_top1"]["mean"], f)
    t.note("Deconvolve → shuffle", "result", "not verified", "E/template_tsr/design.json: preprocessing_null_audit = incomplete")
    t.note("Matched shuffle", "result", "primary control")
    t.num("Subtract → shuffle", "top-1 (%)", "8.37", 100 * p["controls"]["post_subtraction_shuffle_subject_top1"]["mean"], f)
    t.num("Subtract → shuffle", "chance (%)", "8.33", 100 / p["fixed"]["raw"]["candidate_count"], f)
    g = "D/decision_rules/results.csv"
    n = pick(rows(g), rho="0.0", method="ZA_perp_delta_r2")
    t.eq("Nested comparison", "false alarms", "0", n["detected"], g)
    t.eq("Nested comparison", "null data sets", "150", n["n"], g)
    t.note("Label permutation", "result", "null preserved", "labels are not in the design matrix, so refitting leaves the coefficients unchanged")
    return t.check(30)


def t03():
    t = Table("T03", "Main", "Reading EEG: EEG − matched shuffle, within-sentence top-1 (pp)")
    G, D, C, M = "Gate", "Δ top-1 (pp)", "95% CI", "Within ±2 pp"
    inside = lambda lo, hi: -0.02 < float(lo) and float(hi) < 0.02

    def body(row, d, ci, m, lo, hi, src):
        t.num(row, D, d, 100 * float(m), src)
        t.ci(row, C, ci, 100 * float(lo), 100 * float(hi), src)

    def margin(row, mark, lo, hi, src):
        t.flag(row, M, mark, inside(lo, hi), src)

    f = "E/word_linear/summary.json"
    r9 = {(c["target"], c["nuisance_removed"]): c for c in js(f)["contrasts"] if c["contrast"] == "eeg-shuffle"}
    ea = "F/key_probe/summary.json"
    for target, name, d, ci in (("PCA4", "Key", "+0.15", "[−0.85, 1.16]"), ("BART768", "BART", "−0.03", "[−0.37, 0.27]")):
        row, c = f"Ridge / {name} / ZuCo 1.0 / raw", r9[target, False]
        if name == "Key":
            t.flag(row, G, "✓", js(ea)["results"]["0.003"]["word"]["eeg"]["mean"][1] > 0.99, ea)
        else:
            t.dash(row, G)
        body(row, d, ci, c["mean"][1], c["ci95"][0][1], c["ci95"][1][1], f)
        t.dash(row, M)  # no record that the margin was fixed before the result
    f, s = "E/word_mlp/margin_decisions.csv", "E/word_mlp/sensitivity.csv"
    for target, name, res, d, ci, gate, m in (("PCA4", "Key", "False", "+0.22", "[−1.68, 2.09]", "×", "×"), ("PCA4", "Key", "True", "+0.39", "[−1.58, 2.50]", "✓", "×"),
                                              ("BART768", "BART", "False", "+0.29", "[−0.81, 1.55]", "✓", "✓"), ("BART768", "BART", "True", "+0.46", "[−1.74, 2.62]", "✓", "×")):
        row = f"MLP / {name} / ZuCo 1.0 / {'res.' if res == 'True' else 'raw'}"
        x = pick(rows(f), target=target, nuisance_removed=res)
        g = [r["passed"] for r in rows(s) if r["target"] == target and r["nuisance_removed"] == res]
        assert len(g) == 3
        t.flag(row, G, gate, set(g) == {"True"}, s)
        v = [float(x[k]) / 100 for k in ("mean_pp", "ci_low_pp", "ci_high_pp")]
        body(row, d, ci, *v, f)
        margin(row, m, v[1], v[2], f)
    f, s = "E/word_subject_aware/contrasts.csv", "E/word_subject_aware/gate.csv"
    for res, d, ci, m in (("False", "+0.25", "[−1.19, 1.66]", "✓"), ("True", "−0.15", "[−2.17, 2.03]", "×")):
        row = f"MLP+subj. / BART / ZuCo 1.0 / {'res.' if res == 'True' else 'raw'}"
        x = pick(rows(f), nuisance_removed=res)
        g = [r["passed"] for r in rows(s) if r["probe"] == "subject_aware" and r["nuisance_removed"] == res]
        assert len(g) == 3
        t.flag(row, G, "✓", set(g) == {"True"}, s)
        body(row, d, ci, x["mean"], x["ci_low"], x["ci_high"], f)
        margin(row, m, x["ci_low"], x["ci_high"], f)
    f = "E/word_zuco2/contrasts.csv"
    for probe, name, d, ci in (("ridge", "Ridge", "+1.22", "[−1.08, 3.70]"), ("mlp", "MLP", "+0.27", "[−1.60, 2.20]")):
        row = f"{name} / BART / ZuCo 2.0 / res."
        x = pick(rows(f), probe=probe, resid="True", contrast="eeg-shuffle")
        t.flag(row, G, "✓", x["all_seed_sensitivity_passed"] == "True", f)
        body(row, d, ci, x["mean"], x["ci_low"], x["ci_high"], f)
        margin(row, "×", x["ci_low"], x["ci_high"], f)
    new = "E/template_injection_NR_TSR/"
    f = "E/template_injection/contrasts.csv"
    x = pick(rows(f), kind="natural", rho="0.0")
    row = "Template / SR / ZuCo 1.0 / raw"
    t.eq(row, G, "✓", gate_dose(rows(f), kind="shared"), f)
    body(row, "+0.08", "[−0.60, 0.90]", x["mean"], x["ci_low"], x["ci_high"], f)
    t.dash(row, M)
    f, row = new + "raw_TSR/contrasts.csv", "Template / TSR / ZuCo 1.0 / raw"
    x = pick(rows(f), kind="natural", rho="0.0")
    t.eq(row, G, "✓", gate_dose(rows(f), kind="shared"), f)
    body(row, "+0.22", "[−0.96, 1.70]", x["mean"], x["ci_low"], x["ci_high"], f)
    t.dash(row, M)
    for task, d, ci in (("SR", "+0.14", "[−0.60, 1.02]"), ("NR", "−0.12", "[−1.18, 1.23]"), ("TSR", "+0.75", "[−0.64, 2.59]")):
        f, row = f"E/template_label_null/{task}_contrasts.csv", f"Template / {task} / ZuCo 1.0 / dec."
        x = pick(rows(f), rho="0.0", metric="top1")
        g = f if task == "SR" else f"{new}dec_{task}/contrasts.csv"
        t.eq(row, G, "✓" if task == "SR" else "✓ (0.3%)", gate_dose(rows(g), metric="top1"), g)
        body(row, d, ci, x["mean"], x["ci_low"], x["ci_high"], f)
        t.dash(row, M)
    return t.check(60)


def t04():
    t = Table("T04", "Main", "Oracle injection: a code for the target words is added to the EEG features")
    X2, EA2 = "F/bart_routes/", "F/key_dose/"

    def body(row, dose, dose_value, dose_src, m, s, d, ci, vm, vs, vd, lo, hi, src, ci_src):
        (t.eq if dose == "0" else t.num)(row, "Dose (%)", dose, dose_value, dose_src)
        t.num(row, "Top-1 matched (%)", m, vm, src)
        t.num(row, "Top-1 shuffled (%)", s, vs, src)
        t.num(row, "Δ top-1 (pp)", d, vd, src)
        t.ci(row, "95% CI", ci, lo, hi, ci_src)

    s2, r2 = js(X2 + "summary.json"), rows(X2 + "results.csv")

    def bart(row, kind, dose, m, s, d, ci):
        x = s2["results"][kind]
        rho = 0 if kind == "zero" else 100 * mean(float(r["actual_test_rho"]) for r in r2 if r["kind"] == kind and r["mode"] == "eeg")
        lim, src = [100 * v[2] for v in x["eeg_minus_shuffle"]["ci95"]], X2 + "summary.json"
        if kind == "zero":
            lim, src = crossed("BART", "EEG - Shuffle", "Top-1"), CROSSED
        body(row, dose, rho, X2 + "results.csv", m, s, d, ci, 100 * x["conditions"]["eeg"]["mean"][2], 100 * x["conditions"]["shuffle"]["mean"][2],
             100 * x["eeg_minus_shuffle"]["mean"][2], *lim, X2 + "summary.json", src)

    bart("BART / None", "zero", "0", "2.1", "1.9", "+0.2", "[−1.1, 1.7]")
    f = EA2 + "summary.json"
    x = js(f)["results"]["0.3"]
    rho = 100 * mean(float(r["actual_test_rho"]) for r in rows(EA2 + "results.csv") if r["rho"] == "0.3" and r["mode"] == "eeg")
    body("BART / Key / Random", "19.9", rho, EA2 + "results.csv", "2.0", "1.9", "+0.1", "[−1.9, 1.8]", 100 * x["conditions"]["eeg"]["mean"][2],
         100 * x["conditions"]["shuffle"]["mean"][2], 100 * x["eeg_minus_shuffle"]["mean"][2], *[100 * v[2] for v in x["eeg_minus_shuffle"]["ci95"]], f, f)
    bart("BART / Token / Aligned / 0.6", "aligned01", "0.6", "2.3", "2.2", "+0.1", "[−1.5, 1.6]")
    bart("BART / Token / Aligned / 1.7", "aligned03", "1.7", "2.3", "2.3", "+0.0", "[−1.5, 1.5]")
    bart("BART / Token / Aligned / 5.8", "aligned10", "5.8", "35.3", "2.2", "+33.1*", "[22.6, 44.1]")
    bart("BART / Token / Aligned / 19.3", "aligned30", "19.3", "50.7", "2.1", "+48.5*", "[39.0, 58.1]")
    bart("BART / Token / Random", "unaligned30", "19.3", "2.5", "1.9", "+0.7", "[−0.8, 2.3]")
    fr, fc = FLAN + "results.csv", FLAN + "contrasts.csv"
    for row, route, rho, contrast, dose, m, s, d, ci in (
            ("None", "natural", 0, "natural_EEG_minus_shuffle", "0", "2.0", "1.9", "+0.1", "[−2.0, 2.2]"),
            ("Token / Aligned / 6.0", "aligned", 0.1, "aligned10_gap", "6.0", "5.4", "2.0", "+3.4", "[−0.4, 10.1]"),
            ("Token / Aligned / 19.8", "aligned", 0.3, "aligned30_gap", "19.8", "33.0", "2.1", "+30.9*", "[20.2, 42.7]"),
            ("Token / Random", "unaligned", 0.3, "unaligned30_gap", "19.8", "2.3", "2.0", "+0.3", "[−1.5, 2.2]")):
        g = {k: [r for r in rows(fr) if r["route"] == route and float(r["rho"]) == rho and r["mode"] == k] for k in ("eeg", "shuffle")}
        assert len(g["eeg"]) == len(g["shuffle"]) == 5
        c = pick(rows(fc), contrast=contrast, metric="Top1_fraction")
        body("Flan-T5 / " + row, dose, 0 if rho == 0 else 100 * mean(float(r["actual_test_rho"]) for r in g["eeg"]), fr, m, s, d, ci,
             *[100 * mean(float(r["retrieval_top1"]) for r in g[k]) for k in ("eeg", "shuffle")], 100 * float(c["mean"]),
             100 * float(c["ci_low"]), 100 * float(c["ci_high"]), fr, fc)
    f = "F/key_probe/summary.json"
    t.num("Caption", "ridge recovery of the Key code (%)", "99.9", 100 * js(f)["results"]["0.003"]["word"]["eeg"]["mean"][1], f)
    t.eq("Caption", "seeds", "5", len(s2["seeds"]), X2 + "summary.json")
    t.eq("Caption", "seeds, Key row", "3", len(js(EA2 + "summary.json")["seeds"]), EA2 + "summary.json")
    return t.check(58)


def t05():
    t = Table("T05", "Main", "Decision rules on simulations built from real listening EEG")
    f = "D/decision_rules/results.csv"
    y = rows(f)
    boot, perm = "detected_subject_boot", "detected_mc"
    for row, method, rule, k, pc, power in (
            ("Nested", "ZA_perp_delta_r2", boot, "0", "0.0", "50"),
            ("Floor-corrected / donor permutation / calibrated", "floor_cal", perm, "7", "4.7", "25"),
            ("Floor-corrected / donor permutation / fixed", "floor_fixed", perm, "4", "2.7", "37"),
            ("Floor-corrected / subject bootstrap / calibrated", "floor_cal", boot, "24", "16.0", "38"),
            ("Floor-corrected / subject bootstrap / fixed", "floor_fixed", boot, "14", "9.3", "40"),
            ("Subtract / subject bootstrap / calibrated", "raw_subtract_cal", boot, "45", "30.0", "42"),
            ("Subtract / subject bootstrap / fixed", "raw_subtract_fixed", boot, "4", "2.7", "21")):
        if row == "Nested":
            t.dash(row, "Null", "τ")
        a, b = pick(y, rho="0.0", method=method, rule=rule), pick(y, rho="0.001", method=method, rule=rule)
        t.eq(row, "False alarms (/150)", k, a["detected"], f)
        t.num(row, "False alarms (%)", pc, 100 * float(a["rate"]), f)
        t.eq(row, "Power (/50)", power, b["detected"], f)
    t.eq("Caption", "null data sets", "150", a["n"], f)
    t.eq("Caption", "injected data sets", "50", b["n"], f)
    t.num("Caption", "shared component (%)", "0.1", 100 * float(b["rho"]), f)
    return t.check(26)
