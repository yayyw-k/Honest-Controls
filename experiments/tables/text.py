"""Numbers that the paper gives in its text or captions and not in a table."""
from ..lib import LATER_SEEDS, SEEDS, Table, js, mean, pick, rows, sd
from .main import BART, BT, CROSSED, EE, FLAN, X5, bart_runs, crossed, runs

DONORS = "A/donors/"


def median(v):
    v = sorted(v)
    return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2


def appendix_a(t):
    f = EE + "test_queries.csv"
    q = [r["task"] for r in rows(f) if r["eligible"] == "1"]
    for name, task, n in (("SR, ZuCo 1.0", "SR_v1", "378"), ("NR, ZuCo 1.0", "NR_v1", "213"), ("NR, ZuCo 2.0", "NR_v2", "470")):
        t.eq("A / SpikeGPT test queries", name, n, q.count(task), f)
    f = EE + "items_outputs.csv"
    by = {}
    for r in rows(f):
        by.setdefault(r["input"], []).append(r)
    top = {k: 100 * mean(float(r["top1_whitespace"]) for r in v) for k, v in by.items()}
    maps = [k for k in by if k.startswith("shuffle_")]
    assert len(maps) == 20
    for name, v, x in (("EEG", "0.39", top["eeg"]), ("Shuffle", "0.38", mean(top[k] for k in maps)), ("Noise", "1.14", top["noise"])):
        t.num("A / SpikeGPT top-1, whitespace split", name, v, x, f)
    distinct = {k: len({r["output_id"] for r in v}) for k, v in by.items()}
    assert len({distinct[k] for k in maps}) == 1
    for name, v, k in (("EEG", "323", "eeg"), ("Shuffle", "323", maps[0]), ("Noise", "476", "noise")):
        t.eq("C / SpikeGPT distinct outputs", name, v, distinct[k], f)
    f, g = DONORS + "candidates.csv", DONORS + "use.csv"
    for name, lo, hi, use in (("SpikeGPT", "1", "8", None), ("BART / Flan-T5", "1", "3", "3"), ("BrainTranslator", "1", "8", "4")):
        n = [int(r["donors"]) for r in rows(f) if r["generator"] == name]
        row = f"A / donors per query, {name}"
        t.num(row, "median", "2", median(n), f)
        t.eq(row, "lowest", lo, min(n), f)
        t.eq(row, "highest", hi, max(n), f)
        if use:
            t.eq(row, "largest use of one recording", use, max(int(r["largest_use"]) for r in rows(g) if r["generator"] == name), g)
    f = "E/word_linear/design.json"
    for part, v in (("train", "274"), ("val", "49"), ("test", "51")):
        t.eq("A / adapter sentences with a donor", part, v, js(f)["n_sentences"][part], f)


def appendix_c_d(t):
    for name, n, v in (("full test set", "full", "17.7"), ("1,061 queries", "eligible", "23.8")):
        if n == "full":
            f = EE + "*_TF_OFF_metrics.json"
            x = js(EE + "eeg_TF_OFF_metrics.json")["BLEU-1"] / js(EE + "noise_TF_OFF_metrics.json")["BLEU-1"]
        else:
            f = X5 + "summary.json"
            x = js(f)["results"]["False"]["BLEU-1"]
            x = x["eeg"] / x["noise"]
        t.num("C / BLEU-1 ratio EEG : noise", name, v, x, f)
    f = X5 + "map_effects.csv"
    t.eq("C / donor maps", "maps with a positive BLEU-1 difference", "20",
         sum(float(r["real_minus_BLEU-1"]) > 0 for r in rows(f) if r["teacher_forcing"] == "False"), f)
    P2, E1 = "D/listening_templates/P2/{}/summary.json", "D/listening_templates/E1/summary.json"
    fwd, rev = (js(P2.format(d))["ZA"]["real"]["subject"] for d in ("fwd", "rev"))
    t.eq("5.2 / listeners with a gain", "of 19", "19", sum(v > 0 for v in fwd.values()), P2.format("fwd"))
    pairs = js(E1)["basic/all/raw"]["paired_subject_mapping"]
    gain = [fwd[a] - rev[b] for a, b in pairs.items()]
    t.eq("D / listeners who heard both", "number", "4", len(gain), E1)
    t.num("D / listeners who heard both", "smallest gain, forward − reversed", "+0.0006", min(gain), P2.format("*"))
    t.num("D / listeners who heard both", "largest gain, forward − reversed", "+0.0019", max(gain), P2.format("*"))


def appendix_e(t):
    f = "E/word_signflip/contrasts.csv"
    x = pick(rows(f), contrast="code-shuffle_code", probe="mlp", rho="0.003", nuisance_removed="False")
    t.num("E / sign-flip code, MLP, 0.3%", "Δ (pp)", "+79.1", 100 * float(x["mean"]), f)
    t.ci("E / sign-flip code, MLP, 0.3%", "95% CI", "[76.9, 81.1]", 100 * float(x["ci_low"]), 100 * float(x["ci_high"]), f)
    f = "E/word_mlp/results.csv"
    for row, inp, removed, target, lo, hi in (("length and position, Key", "length_position", "False", "PCA4", "20.9", "24.1"),
                                              ("length and position, BART", "length_position", "False", "BART768", "26.4", "31.2"),
                                              ("eye tracking, BART, residual", "eye", "True", "BART768", "18.6", "20.0")):
        v = [100 * float(r["within_sentence_top1"]) for r in rows(f) if (r["input"], r["nuisance_removed"], r["target"]) == (inp, removed, target)]
        assert len(v) == 3
        t.num("E / MLP top-1 (%), " + row, "lowest seed", lo, min(v), f)
        t.num("E / MLP top-1 (%), " + row, "highest seed", hi, max(v), f)
    f = "E/word_linear/results.csv"
    v = {i: 100 * float(pick(rows(f), input=i, nuisance_removed="True", target="BART768")["vocab_top1"]) for i in ("eeg", "shuffle")}
    row, f2 = "E / vocabulary top-1, ridge, BART residual", "E/word_linear/summary.json"
    t.num(row, "EEG (%)", "1.12", v["eeg"], f)
    t.num(row, "Shuffle (%)", "0.44", v["shuffle"], f)
    d = js(f2)
    c = [q for q in d["contrasts"] if (q["target"], q["nuisance_removed"], q["contrast"]) == ("BART768", True, "eeg-shuffle")][0]
    t.num(row, "Δ (pp)", "+0.68", 100 * c["mean"][3], f2)
    t.ci(row, "95% CI", "[0.05, 1.45]", 100 * c["ci95"][0][3], 100 * c["ci95"][1][3], f2)
    t.eq(row, "contrasts in this family", "48", len(d["contrasts"]) * len(d["contrast_metrics"]), f2)


def appendix_f_g(t):
    f = "F/flan_schedule_first/contrasts.csv"
    x, y = (pick(rows(f), contrast=c, metric="Top1_fraction") for c in ("aligned30_gap", "unaligned30_gap"))
    row = "F / Flan-T5, original schedule, 30% dose"
    t.num(row, "aligned gap (pp)", "+0.3", 100 * float(x["mean"]), f)
    t.ci(row, "aligned gap 95% CI", "[−1.1, 1.9]", 100 * float(x["ci_low"]), 100 * float(x["ci_high"]), f)
    t.num(row, "random gap (pp)", "+0.1", 100 * float(y["mean"]), f)
    f = FLAN + "results.csv"
    v = [float(r["bleu1"]) for r in rows(f) if r["route"] == "natural" and r["mode"] == "zero_length"]
    t.num("F / Flan-T5, length only", "BLEU-1 of the collapsed run", "2.2", min(v), f)
    s = [sd(r["bleu1"] for r in bart_runs(m)) for m in ("eeg", "shuffle", "noise", "zero_length", "eye")]
    t.num("F / BART, SD of BLEU-1 over ten seeds", "smallest", "0.7", min(s), BART)
    t.num("F / BART, SD of BLEU-1 over ten seeds", "largest", "2.5", max(s), BART)
    e, h = ([r["bleu1"] for r in bart_runs(m)] for m in ("eeg", "shuffle"))
    for name, part, family, v, ci in (("first five seeds", slice(0, 5), "BART", "−0.11", "[−1.18, 0.95]"), ("later five seeds", slice(5, 10), None, "+1.58", "[0.09, 3.77]")):
        row = "F / BART, EEG − Shuffle, " + name
        t.num(row, "Δ BLEU-1", v, mean(e[part]) - mean(h[part]), BART)
        t.ci(row, "95% CI", ci, *crossed(family or LATER_FAMILY, "EEG - Shuffle"), CROSSED)
    a, b = (runs(BT, m) for m in ("eeg", "shuffle"))
    for s, x, y, v in zip(SEEDS, a, b, ("−3.7", "+1.2", "+0.4", "−1.1", "+7.8")):
        t.num("F / BrainTranslator, 30 epochs, EEG − Shuffle", f"seed {s}", v, x["bleu1"] - y["bleu1"], BT)
    f = "G/bart_long_schedule/contrasts.csv"
    y = rows(f)
    seeds = lambda c: [float(v) for v in pick(y, comparison=c, epoch="10", metric="BLEU1")["seed_values"].strip("[]").split(",")]  # noqa: E731
    d, h = seeds("natural_eeg-natural_shuffle"), seeds("natural_shuffle")
    row = "G / BART, 10 epochs, natural EEG"
    t.num(row, "Δ BLEU-1, first two seeds", "+5.24", mean(d[:2]), f)
    t.num(row, "shuffle BLEU-1, new seeds, lowest", "9.6", min(h[2:]), f)
    t.num(row, "shuffle BLEU-1, new seeds, highest", "11.9", max(h[2:]), f)
    t.flag(row, "first two shuffle runs between 5 and 6", "✓", all(5 <= x < 6 for x in h[:2]), f)
    x = pick(y, comparison="natural_eeg-natural_shuffle", epoch="10", metric="NegativeMeanRank")
    t.num(row, "rank gap", "0.76", x["mean"], f)
    t.ci(row, "rank gap 95% CI", "[−1.39, 2.91]", x["ci_low"], x["ci_high"], f)


def appendix_h(t):
    S, R, Y = "H/semkey_strict_20maps/", "H/semkey_relaxed_by_corpus/map_effects.csv", "H/semkey_strata/"
    c = js("H/semkey_strict/coverage.json")
    t.num("H / strict matching", "share of the test set (%)", "8.2", 100 * c["eligible"] / c["official_rows"], "H/semkey_strict/coverage.json")
    d = js(S + "overlap_stats.json")
    t.num("H / strict matching", "queries with one donor (%)", "94", 100 * d["allowed_donor_count_distribution"]["1"] / d["eligible"], S + "overlap_stats.json")
    v = [100 * float(r["gap_4way"]) for r in rows(S + "map_effects.csv") if r["route"] == "direct_only"]
    assert len(v) == 20
    t.num("H / strict matching", "direct path, 4-way, lowest map (pp)", "12.2", min(v), S + "map_effects.csv")
    t.num("H / strict matching", "direct path, 4-way, highest map (pp)", "12.7", max(v), S + "map_effects.csv")
    t.num("H / strict matching", "guidance path, preference (pp)", "+0.4", 100 * js(S + "summary.json")["guidance_only_recipient_preference"]["mean"], S + "summary.json")
    f = S + "split_overlap.json"
    for name, k, v in (("shared texts", "text", "0"), ("shared sentence identifiers", "uid", "0"), ("shared participants", "subject", "30")):
        t.eq("H / training and test set", name, v, js(f)[f"train_test_{k}_overlap"], f)
    for corpus, name in (("all", "both corpora"), ("ZuCo1", "ZuCo 1.0"), ("ZuCo2", "ZuCo 2.0")):
        for metric in ("4way", "recipient_preference"):
            v = [float(r["mean"]) for r in rows(R) if r["corpus"] == corpus and r["metric"] == metric]
            assert len(v) == 20
            t.eq("H / relaxed matching, positive maps", f"{name}, {metric}", "20", sum(x > 0 for x in v), R)
    f = Y + "regressions.json"
    x = [r for r in js(f) if r["scope"] == "Y1b_all" and r["metric"] == "4way"][0]["terms"]["L_chars"]
    t.num("H / word-length distance", "slope", "−0.02", x["coef"], f)
    t.ci("H / word-length distance", "slope 95% CI", "[−0.07, 0.02]", x["ci_low"], x["ci_high"], f)
    x = pick(rows(Y + "L_proxy_correlations.csv"), source="Y1b", map="pooled")
    t.num("H / word-length distance", "r of the two versions", "0.54", x["pearson"], Y + "L_proxy_correlations.csv")
    t.eq("H / word-length distance", "pairs with recovered fixations", "12,313", x["n_pairs"], Y + "L_proxy_correlations.csv")


LATER_FAMILY = "BART, later seeds"


def text():
    t = Table("TEXT", "Main", "Numbers in the text of the paper that are in no table")
    for part in (appendix_a, appendix_c_d, appendix_e, appendix_f_g, appendix_h):
        part(t)
    return t.check()
