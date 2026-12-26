"""Tables 1-5 (main text)."""
from ..lib import SEEDS, Table, js, mean, pick, rows

X5 = "C/spikegpt_maps20/"
EE = "C/spikegpt_shared/"
BART = "F/bart_adapter/"
FLAN = "F/flan_routes/"
BT = "F/braintranslator/results_extended_30ep/"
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


def runs(folder, mode):
    return [js(f"{folder}{mode}_seed{s}/metrics.json") for s in SEEDS]


def t01():
    t = Table("T01", "Main", "Generator audit: true EEG against control inputs")
    top = spikegpt_top1()
    q = js(X5 + "summary.json")["results"]["False"]["BLEU-1"]
    ee = js(EE + "summary.json")["primary_bleu1_delta_pp"]
    for name, bleu, top1, k, b in (("EEG", "7.61", "0.48", "eeg", "eeg"), ("Shuffle", "7.44", "0.42", "shuffle", "shuffle_mean"),
                                   ("Noise (test time only)", "0.32", "1.22", "noise", "noise")):
        row = "SpikeGPT / " + name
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

    def family(label, load, spec, rank, src):
        """spec rows: input name, mode, BLEU-1, top-1, rank, delta, CI."""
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
            t.ci(row, "95% CI", ci, *crossed(label, f"EEG - {name}"), CROSSED)

    family("BART", lambda m: runs(BART + "final/", m), [
        ("EEG", "eeg", "14.11", "2.11", "25.58", None, None),
        ("Shuffle", "shuffle", "14.22", "1.93", "25.60", "−0.11", "[−1.18, 0.95]"),
        ("Noise", "noise", "14.83", "2.14", "24.90", "−0.73", "[−2.14, 0.65]"),
        ("Length only", "zero_length", "15.46", "3.17", "22.54", "−1.36", "[−3.25, 0.67]"),
        ("Eye tracking", "eye", "15.69", "4.00", "22.75", "−1.59*", "[−3.04, −0.05]"),
    ], "retrieval_mean_rank", BART + "final/*/metrics.json")

    stored = [r for r in rows(FLAN + "results.csv") if r["route"] == "natural"]

    def flan(mode):
        out = [dict(bleu1=float(r["bleu1"]), retrieval_top1=float(r["retrieval_top1"]), mean_rank=float(r["mean_rank"]))
               for r in stored if r["mode"] == mode]
        assert len(out) == 5
        return out

    family("Flan-T5", flan, [
        ("EEG", "eeg", "13.49", "2.04", "25.80", None, None),
        ("Shuffle", "shuffle", "14.41", "1.93", "25.93", "−0.92", "[−2.60, 0.67]"),
        ("Noise", "noise", "11.97", "2.39", "25.50", "+1.52*", "[0.44, 2.50]"),
        ("Length only", "zero_length", "12.19", "1.96", "26.01", "+1.30", "[−2.03, 6.24]"),
        ("Eye tracking", "eye", "14.59", "2.36", "25.60", "−1.10", "[−3.16, 0.90]"),
    ], "mean_rank", FLAN + "results.csv")

    family("BrainTranslator", lambda m: runs(BT, m), [
        ("EEG", "eeg", "7.67", "2.05", "21.45", None, None),
        ("Shuffle", "shuffle", "6.73", "2.20", "21.04", "+0.93", "[−2.22, 4.71]"),
        ("Noise", "noise", "8.37", "2.05", "21.10", "−0.70", "[−2.44, 1.44]"),
        ("Eye tracking", "eye", "7.94", "2.39", "21.15", "−0.27", "[−2.22, 1.55]"),
    ], "mean_rank", BT + "*/metrics.json")

    t.eq("Caption / SpikeGPT", "queries", "1,061", js(EE + "matched_design.json")["eligible"], EE + "matched_design.json")
    t.eq("Caption / SpikeGPT", "candidates", "103", js(X5 + "bootstrap_design.json")["n_normalized_references"], X5 + "bootstrap_design.json")
    t.eq("Caption / SpikeGPT", "checkpoints", "1", len(js(EE + "source_hashes.json")), EE + "source_hashes.json")
    for label, m, cand, n, k, src in (("BART", runs(BART + "final/", "eeg"), "retrieval_candidates", "602", "51", BART + "final/"),
                                      ("BrainTranslator", runs(BT, "eeg"), "candidates", "371", "40", BT)):
        t.eq("Caption / " + label, "queries", n, m[0]["test_samples"], src)
        t.eq("Caption / " + label, "candidates", k, m[0][cand], src)
        t.eq("Caption / " + label, "seeds", "5", len(m), src)
    items = rows(FLAN + "items.csv")
    first = [r for r in items if r["seed"] == "42" and r["input"] == "eeg"]
    t.eq("Caption / Flan-T5", "queries", "602", len(first), FLAN + "items.csv")
    t.eq("Caption / Flan-T5", "candidates", "51", len({r["sentence"] for r in first}), FLAN + "items.csv")
    t.eq("Caption / Flan-T5", "seeds", "5", len({r["seed"] for r in items}), FLAN + "items.csv")
    return t.check(97)


def t02():
    t = Table("T02", "Main", "Controls against the three requirements")
    marks = {"Noise at test time": "×✓✓", "Shuffle → subtract": "✓××", "Deconvolve → shuffle": "✓✓∼", "Matched shuffle": "✓∼∼",
             "Subtract → shuffle": "✓✓✓", "Nested comparison": "✓✓✓", "Label permutation": "✓✓✓"}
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
    """PENDING: three template gate cells (raw TSR, deconvolved NR and TSR). All other cells are settled."""
    t = Table("T03", "Main", "Reading EEG: EEG − matched shuffle, within-sentence top-1 (pp)", status="PENDING")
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
    untested = "no sensitivity test at the 0.1% dose for this reading task"
    f = "E/template_injection/contrasts.csv"
    x = pick(rows(f), kind="natural", rho="0.0")
    row = "Template / SR / ZuCo 1.0 / raw"
    t.flag(row, G, "✓", pick(rows(f), kind="shared", rho="0.001")["detected"] == "True", f)
    body(row, "+0.08", "[−0.60, 0.90]", x["mean"], x["ci_low"], x["ci_high"], f)
    t.dash(row, M)
    f, row = "E/template_tsr/results.csv", "Template / TSR / ZuCo 1.0 / raw"
    x = pick(rows(f), condition="raw_shuffle")
    t.pending(row, G, untested)
    body(row, "+0.22", "[−0.58, 1.09]", x["observed_minus_null"], x["ci_low"], x["ci_high"], f)
    t.dash(row, M)
    for task, d, ci in (("SR", "+0.14", "[−0.60, 1.02]"), ("NR", "−0.12", "[−1.18, 1.23]"), ("TSR", "+0.75", "[−0.64, 2.59]")):
        f, row = f"E/template_label_null/{task}_contrasts.csv", f"Template / {task} / ZuCo 1.0 / dec."
        x = pick(rows(f), rho="0.0", metric="top1")
        if task == "SR":
            t.flag(row, G, "✓", pick(rows(f), rho="0.001", metric="top1")["detected"] == "True", f)
        else:
            t.pending(row, G, untested)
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
