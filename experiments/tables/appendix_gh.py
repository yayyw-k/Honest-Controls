"""Tables 24 (long schedule), 27 and 28 (SemKey) and 29 (units behind each analysis)."""
import re

from ..lib import Table, js, pick, rows, text
from .appendix_d import LD, LT, RULES
from .appendix_f import BT30, ROUTES
from .main import BART, EE, FLAN, X5, bart_runs, runs

SK = "H/semkey_strict/"


def t24():
    t = Table("T24", "G", "Long training schedule (BART adapter, 5 seeds)")
    f = "G/bart_long_schedule/contrasts.csv"
    y = rows(f)
    spec = (("Natural", "natural", "2", "12.45 12.71 −0.27 [−1.39,0.62] 2.1 1.9 +0.2 [−1.8,1.9]"), ("Natural", "natural", "5", "11.68 10.49 +1.19 [−0.68,3.27] 3.2 1.4 +1.8 [−0.6,5.0]"),
            ("Natural", "natural", "10", "11.14 8.78 +2.37* [0.04,4.88] 3.5 3.2 +0.3 [−2.4,3.2]"),
            ("Key 30%", "wordkey", "2", "12.89 12.81 +0.08 [−1.23,1.47] 1.6 2.3 −0.7 [−2.8,1.4]"), ("Key 30%", "wordkey", "5", "10.58 11.62 −1.04 [−2.64,0.32] 2.4 3.0 −0.6 [−3.7,2.0]"),
            ("Key 30%", "wordkey", "10", "11.39 11.08 +0.31 [−1.24,1.77] 5.5 2.5 +3.0 [−0.6,7.0]"),
            ("Aligned 30%", "aligned", "2", "28.89 12.59 +16.30* [14.14,18.45] 55.8 2.5 +53.3* [44.5,61.7]"), ("Aligned 30%", "aligned", "5", "25.53 10.77 +14.76* [12.08,17.49] 48.3 2.3 +46.0* [37.2,54.8]"),
            ("Aligned 30%", "aligned", "10", "21.86 10.25 +11.61* [9.27,13.89] 38.9 2.7 +36.1* [28.0,44.4]"))
    for name, kind, epoch, v in spec:
        row, v = f"{name} / epoch {epoch}", v.split()
        for j, (label, metric, k) in enumerate((("BLEU-1", "BLEU1", 1), ("Top-1", "Top1_fraction", 100))):
            for i, (col, comp) in enumerate((("M", kind + "_eeg"), ("S", kind + "_shuffle"), ("Δ", f"{kind}_eeg-{kind}_shuffle"))):
                x = pick(y, comparison=comp, epoch=epoch, metric=metric)
                t.num(row, f"{label} {col}", v[4 * j + i], k * float(x["mean"]), f)
            t.ci(row, f"{label} Δ 95% CI", v[4 * j + 3], k * float(x["ci_low"]), k * float(x["ci_high"]), f)
    x = pick(y, comparison="natural_eeg-natural_shuffle", epoch="10", metric="BLEU1")
    t.ci("Caption", "seed-only CI, natural, epoch 10, BLEU-1", "[−1.18, 5.92]", x["seed_ci_low"], x["seed_ci_high"], f)
    t.eq("Caption", "seeds", "5", len(js("G/bart_long_schedule/design.json")["seeds"]), "G/bart_long_schedule/design.json")
    return t.check(74)


def t27():
    t = Table("T27", "H", "SemKey, strict matching (369 queries, one donor map): scores under each input condition")
    s, m, cb = js(SK + "summary.json"), js(SK + "minilm_summary.json")["conditions"], SK + "semkey_crossed_bootstrap.txt"
    for row, k, v, ci in (("Real", "real", "0.599 71.3 47.7 28.2 14.1 0.626", "[0.541, 0.706]"), ("Direct swapped", "direct_only", "0.417 58.0 31.7 15.2 8.4 0.390", "[0.305, 0.479]"),
                          ("Guidance swapped", "guidance_only", "0.599 70.2 47.7 27.9 15.7 0.623", "[0.528, 0.711]"), ("Both swapped", "both", "0.409 58.3 32.5 16.3 8.4 0.379", "[0.295, 0.463]"),
                          ("Guidance, other labels", "guidance_random", "0.596 67.5 46.9 26.3 14.1 0.604", "[0.516, 0.690]"), ("Noise", "noise", "0.507 56.4 34.4 12.2 7.0 0.523", "[0.435, 0.606]"),
                          ("Zero", "zero", "0.496 57.7 30.4 11.7 5.4 0.504", "[0.428, 0.581]")):
        v = v.split()
        t.num(row, "Preference", v[0], s[k]["recipient_preference"], SK + "summary.json")
        for p, n in zip(v[1:5], (2, 4, 10, 24)):
            t.num(row, f"{n}-way (%)", p, 100 * s[k][f"{n}_way"], SK + "summary.json")
        t.num(row, "MiniLM preference", v[5], m[k]["recipient_preference"], SK + "minilm_summary.json")
        line = [x for x in text(cb).splitlines() if re.match(rf"\s*{k}\b", x) and "[" in x][0]
        t.ci(row, "MiniLM 95% CI", ci, *re.search(r"\[\s*(-?[\d.]+)[ ,]+(-?[\d.]+)\s*\]", line).groups(), cb)
    t.eq("Caption", "queries", "369", s["real"]["n"], SK + "summary.json")
    return t.check(50)


def t28():
    t = Table("T28", "H", "SemKey path swaps: drop (pp) when one path receives another sentence's input, 20 donor maps")
    A, B, C, S = "H/semkey_strict_20maps/summary.json", "H/semkey_relaxed/summary.json", "H/semkey_relaxed_by_corpus/contrasts.csv", "H/semkey_strata/strata_effects.csv"
    cols = (("Direct Δ 4-way", "direct_only", "4way"), ("Direct Δ pref.", "direct_only", "recipient_preference"), ("Guidance Δ 4-way", "guidance_only", "4way"))

    def put(row, values, get, src):
        for (col, route, metric), v in zip(cols, values):
            if not v:
                t.dash(row, col, col + " 95% CI")
                continue
            d, ci = v.split(" ", 1)
            m, lo, hi = [100 * float(x) for x in get(route, metric)]
            t.num(row, col, d, m, src)
            t.ci(row, col + " 95% CI", ci, lo, hi, src)

    def summary(path):
        x = js(path)
        return lambda route, metric: (x[f"{route}_{metric}"]["mean"], *x[f"{route}_{metric}"]["ci95"])

    def row_of(x):
        return x["mean"], x["ci_low"], x["ci_high"]

    t.eq("Strict / All", "Queries", "369", js(SK + "coverage.json")["eligible"], SK + "coverage.json")
    put("Strict / All", ("+12.5* [1.8, 22.7]", "+23.2* [10.8, 34.4]", "+3.8 [−1.6, 9.3]"), summary(A), A)
    corpus, strata = rows(C), rows(S)
    for row, name, n, v in (("Relaxed / All", "all", "3,621", None), ("Relaxed / ZuCo 1.0", "ZuCo1", "1,828", ("+8.3* [4.4, 12.3]", "+11.8* [6.7, 17.2]", "")),
                            ("Relaxed / ZuCo 2.0", "ZuCo2", "1,793", ("+11.7* [6.7, 16.5]", "+18.7* [13.3, 24.0]", ""))):
        t.eq(row, "Queries", n, pick(corpus, corpus=name, route="direct_only", metric="4way")["unique_recipient_positions"], C)
        if v is None:
            put(row, ("+10.0* [6.8, 13.3]", "+15.3* [11.3, 19.3]", "+0.2 [−1.2, 1.7]"), summary(B), B)
        else:
            put(row, v, lambda route, metric: row_of(pick(corpus, corpus=name, route=route, metric=metric)), C)
    for row, pred, stratum, v in (("Length: low", "L_full", "low", ("+10.6* [5.1, 16.4]", "+14.4* [7.8, 21.5]", "")), ("Length: mid", "L_full", "middle", ("+12.6* [7.2, 18.0]", "+19.9* [14.1, 25.8]", "")),
                                  ("Length: high", "L_full", "high", ("+6.8* [2.1, 11.6]", "+11.5* [4.9, 18.2]", "")), ("Mask: low", "M", "low", ("+10.6* [5.3, 15.8]", "+13.9* [7.7, 20.2]", "")),
                                  ("Mask: mid", "M", "middle", ("+10.7* [5.6, 16.1]", "+17.6* [11.7, 23.7]", "")), ("Mask: high", "M", "high", ("+8.8* [3.8, 13.6]", "+14.3* [8.3, 20.4]", ""))):
        t.dash("Relaxed / " + row, "Queries")
        put("Relaxed / " + row, v, lambda route, metric: row_of(pick(strata, scope="Y1b_all", metric=metric, predictor=pred, stratum=stratum)), S)
    t.eq("Caption", "donor maps", "20", js(A)["direct_only_4way"]["n_maps"], A)
    return t.check(71)


def t29():
    t = Table("T29", "A", "Units behind each analysis")

    def unit(row, col, reported, values, src):
        """`reported` is a phrase; its numbers must equal the stored counts, in order."""
        found = [x.replace(",", "") for x in re.findall(r"\d[\d,]*", reported)]
        assert found == [str(v) for v in values], (row, col, found, values)
        t._add(row, col, reported, "; ".join(str(v) for v in values), src, "match")

    def contrast(row, kind):
        t.note(row, "Contrast", kind, "design of the experiment")

    H, REP = "Held-out units", "Replication"
    row, m = "BART / Flan-T5 adapter", runs(BART + "final/", "eeg")
    subjects = len({r["subject"] for r in rows(BART + "items.csv")})
    unit(row, H, "602 queries, 51 sentences, 12 subjects", [m[0]["test_samples"], m[0]["retrieval_candidates"], subjects], BART + "items.csv")
    unit(row, REP, "10 / 5 seeds", [len({r["seed"] for r in bart_runs("eeg")}), len({r["seed"] for r in rows(FLAN + "results.csv") if r["route"] == "natural"})],
         BART + "; " + FLAN + "results.csv")
    contrast(row, "retrain; substitute")
    row, m = "BrainTranslator", runs(BT30, "eeg")
    unit(row, H, "371 queries, 40 sentences", [m[0]["test_samples"], m[0]["candidates"]], BT30)
    unit(row, REP, "5 seeds, 2 schedules", [len(m), 2], "F/braintranslator/")
    contrast(row, "retrain; substitute (30 epochs only)")
    row, n_ref = "SpikeGPT-based generator", js(X5 + "bootstrap_design.json")["n_normalized_references"]
    d = js(EE + "matched_design.json")
    unit(row, H, "1,061 eligible of 1,421; 103 references", [d["eligible"], js(EE + "matched_design.json")["n"], n_ref], EE + "matched_design.json")
    unit(row, REP, "1 checkpoint, 20 maps", [len(js(EE + "source_hashes.json")), js(X5 + "summary.json")["margin_decision"]["n_maps"]], X5 + "summary.json")
    contrast(row, "substitute")
    row, y = "SpikeGPT noise retraining", rows("C/spikegpt_noise_training/results.csv")
    unit(row, H, "same 1,061", [y[0]["n"]], "C/spikegpt_noise_training/results.csv")
    unit(row, REP, "2 training runs", [len({r["cell"].split("_")[0] for r in y if "train-noise" in r["cell"]})], "C/spikegpt_noise_training/results.csv")
    contrast(row, "retrain")
    row, cv = "SemKey, strict / relaxed", js(SK + "coverage.json")
    relaxed = pick(rows("H/semkey_relaxed_by_corpus/contrasts.csv"), corpus="all", route="direct_only", metric="4way")["unique_recipient_positions"]
    unit(row, H, "369 / 3,621 of 4,512", [cv["eligible"], relaxed, cv["official_rows"]], SK + "coverage.json")
    unit(row, REP, "1 checkpoint, 20 maps", [1, js("H/semkey_strict_20maps/summary.json")["direct_only_4way"]["n_maps"]], "H/semkey_strict_20maps/summary.json")
    contrast(row, "substitute")
    row = "Injection into adapters"
    unit(row, H, "602 queries", [runs(BART + "final/", "eeg")[0]["test_samples"]], BART + "final/")
    unit(row, REP, "5 seeds (Key: 3)", [len(js(ROUTES + "summary.json")["seeds"]), len(js("F/key_dose/summary.json")["seeds"])], ROUTES + "summary.json; F/key_dose/summary.json")
    contrast(row, "retrain")
    row, w = "Ridge / MLP word probes, ZuCo 1.0", js("E/word_linear/design.json")
    unit(row, H, "3,650 slots, 51 sentences", [w["n_slots"]["test"], w["n_sentences"]["test"]], "E/word_linear/design.json")
    unit(row, REP, "1 / 3 seeds", [1, len(js("E/word_mlp/design.json")["training_seeds"])], "E/word_mlp/design.json")
    contrast(row, "retrain")
    row, f = "Ridge / MLP word probes, ZuCo 2.0", "E/word_zuco2/design.json"
    unit(row, H, "4,040 slots, 38 sentences", [js(f)["test_slots"], js(f)["test_sentences"]], f)
    unit(row, REP, "1 / 3 seeds", [1, len({r["seed"] for r in rows("E/word_zuco2/results.csv") if r["probe"] == "mlp"})], "E/word_zuco2/results.csv")
    contrast(row, "retrain")
    row, w = "Reading templates", js("E/template_tsr/design.json")
    unit(row, H, "64 candidate words, 10 subjects", [w["candidates"], len(w["subjects"])], "E/template_tsr/design.json")
    unit(row, REP, "20 donor draws", [w["donor_repeats"]], "E/template_tsr/design.json")
    contrast(row, "substitute")
    row, q = "Listening templates", [js(f"{LT}P1/{d}/extended/design.json") for d in ("fwd", "rev")]
    unit(row, H, "19 forward, 10 reversed", [len(x["subjects"]) for x in q], LT + "P1/*/extended/design.json")
    unit(row, REP, "20 donor repeats", [q[0]["repeats"]], LT + "P1/*/extended/design.json")
    contrast(row, "substitute")
    row, q = "Listening learned decoder", [js(f"{LD}fold{f}_seed20261208/split_manifest.json")["test"]["subjects"] for f in (1, 2)]
    unit(row, H, "6 held-out participants, 2 folds", [len(set(q[0]) | set(q[1])), 2], LD + "fold*_seed20261208/split_manifest.json")
    unit(row, REP, "3 seeds", [3], LD)
    contrast(row, "substitute")
    row, y = "Listening simulations", rows(RULES)
    unit(row, H, "16 participants", [len(js("D/null_simulation/design.json")["subjects"])], "D/null_simulation/design.json")
    n = [pick(y, rho=r, method="floor_cal", rule="detected_mc")["n"] for r in ("0.0", "0.001")]
    unit(row, REP, "150 null, 50 per dose", n, RULES)
    t.dash(row, "Contrast")
    return t.check(36)
