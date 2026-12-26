"""Tables 19, 21-26 and 31: generators and injection."""
from collections import Counter

from injection.rms_cosine import bart_delivery, flan_delivery

from ..lib import SEEDS, Table, js, mean, pick, rows, sd
from .main import BART, FLAN, runs

ROUTES, BUDGET = "F/bart_routes/", "F/information_budget/"
BT5, BT30 = "F/braintranslator/results_required_5ep/", "F/braintranslator/results_extended_30ep/"
T_DF4 = 2.7764451051977987  # 97.5% point of Student's t, 4 degrees of freedom


def t19():
    t = Table("T19", "F", "Same input, probe versus generator: sentence-level top-1 (%)")
    f, s = BUDGET + "matched_information_budget_extended.csv", BUDGET + "summary.json"
    for row, audit, inp, chance, probe, ci, gen, bits in (
            ("BART adapter (51) / EEG", "model_audit", "EEG", "1.96", "3.79", "[1.4, 6.7]", "2.11", "0.090"),
            ("BART adapter (51) / Eye tracking", "model_audit", "ET", "1.96", "17.28", "[11.9, 23.3]", "4.00", "1.068"),
            ("BrainTranslator (40) / EEG", "public_audit", "EEG", "2.50", "2.96", "[0.3, 7.3]", "2.05", "0.015"),
            ("BrainTranslator (40) / Eye tracking", "public_audit", "ET", "2.50", "17.52", "[11.1, 24.9]", "2.39", "0.930")):
        x = pick(rows(f), audit=audit, input=inp)
        q = [r for r in js(s)["rows"] if (r["source"], r["audit"], r["input"]) == ("probe_extended", audit, inp)][0]
        t.num(row, "Chance (%)", chance, x["chance_pct"], f)
        t.num(row, "Probe (%)", probe, x["probe_top1_pct"], f)
        t.ci(row, "Probe 95% CI", ci, *[100 * v for v in q["ci95_conditional"]], s)
        t.num(row, "Generator (%)", gen, x["generator_top1_pct"], f)
        t.num(row, "Bits", bits, x["probe_bits_per_sentence"], f)
    t.eq("Caption", "generator seeds", "5", x["generator_seeds_completed"], f)
    return t.check(21)


def t21():
    t = Table("T21", "F", "Injection, raw scores: mean ± SD over 5 training seeds")
    bart, flan = rows(ROUTES + "results.csv"), rows(FLAN + "results.csv")
    cols = (("BLEU-1 M", "bleu1", "eeg", 1), ("BLEU-1 S", "bleu1", "shuffle", 1), ("Top-1 M", "retrieval_top1", "eeg", 100), ("Top-1 S", "retrieval_top1", "shuffle", 100))
    for row, kind, route, rho, b, f in (
            ("None / – / 0", "zero", "natural", 0, "14.1±1.0 14.2±1.0 2.1±0.2 1.9±0.1", "13.5±1.3 14.4±1.0 2.0±0.4 1.9±0.7"),
            ("Token / Aligned / 1", "aligned01", None, 0, "15.0±0.5 13.9±1.3 2.3±0.1 2.2±0.4", ""),
            ("Token / Aligned / 3", "aligned03", None, 0, "14.7±0.6 14.1±1.0 2.3±0.5 2.3±0.3", ""),
            ("Token / Aligned / 10", "aligned10", "aligned", 0.1, "24.7±0.6 14.0±1.0 35.3±2.8 2.2±0.3", "13.2±2.1 14.2±2.3 5.4±6.5 2.0±0.3"),
            ("Token / Aligned / 30", "aligned30", "aligned", 0.3, "28.7±1.0 14.4±1.3 50.7±3.9 2.1±0.2", "18.6±2.5 13.2±1.6 33.0±9.6 2.1±0.3"),
            ("Token / Random / 30", "unaligned30", "unaligned", 0.3, "14.7±0.9 14.1±0.5 2.5±0.4 1.9±0.2", "13.6±2.2 14.8±1.7 2.3±0.4 2.0±0.3")):
        for name, v, data, src in (("BART", b, [r for r in bart if r["kind"] == kind], ROUTES + "results.csv"),
                                   ("Flan-T5", f, [r for r in flan if r["route"] == route and float(r["rho"]) == rho], FLAN + "results.csv")):
            for i, (col, key, mode, k) in enumerate(cols):
                if not v:
                    t.dash(row, f"{name} {col}")
                    continue
                g = [k * float(r[key]) for r in data if r["mode"] == mode]
                assert len(g) == 5
                t.pm(row, f"{name} {col}", v.split()[i], g, src)
    t.eq("Caption", "seeds", "5", len({r["seed"] for r in bart}), ROUTES + "results.csv")
    return t.check(49)


def t22():
    t = Table("T22", "F", "Aligned versus random delivery at the 30% dose, all metrics")
    f, g = ROUTES + "route_contrast.csv", FLAN + "contrasts.csv"
    names = (("BLEU-1", "BLEU1", 1), ("Top-1 (pp)", "Top1_fraction", 100), ("Rank", "MeanRank", 1), ("Token F1", "TokenF1", 1))
    bart = (("+14.29", "+0.56", "+13.73*", "[10.69, 16.73]"), ("+48.5", "+0.7", "+47.9*", "[38.2, 57.8]"), ("−18.95", "−0.29", "−18.66*", "[−21.90, −15.44]"), ("+0.146", "+0.003", "+0.143*", "[0.112, 0.175]"))
    flan = (("+5.36", "−1.15", "+6.51*", "[2.88, 10.25]"), ("+30.9", "+0.3", "+30.6*", "[20.3, 42.2]"), ("−13.04", "+0.16", "−13.20*", "[−16.97, −9.47]"), ("+0.071", "−0.008", "+0.079*", "[0.039, 0.118]"))
    for (row, metric, k), a, b in zip(names, bart, flan):
        x = pick(rows(f), scope="pooled", metric=metric)
        for col, key, v in zip(("Gap aligned", "Gap random", "Difference"), ("aligned_gap", "unaligned_gap", "D_route"), a):
            t.num("BART / " + row, col, v, k * float(x[key]), f)
        t.ci("BART / " + row, "95% CI", a[3], k * float(x["ci_low"]), k * float(x["ci_high"]), f)
        for col, key, v in zip(("Gap aligned", "Gap random", "Difference"), ("aligned30_gap", "unaligned30_gap", "D_route_30"), b):
            x = pick(rows(g), contrast=key, metric=metric)
            t.num("Flan-T5 / " + row, col, v, k * float(x["mean"]), g)
        t.ci("Flan-T5 / " + row, "95% CI", b[3], k * float(x["ci_low"]), k * float(x["ci_high"]), g)
    t.num("Caption", "nominal dose (%)", "30", 100 * max(float(r["rho"]) for r in rows(ROUTES + "results.csv")), ROUTES + "results.csv")
    return t.check(33)


def t23():
    t = Table("T23", "F", "Flan-T5 schedule selection on validation data")
    f, s = "F/flan_schedule/pilot_table.csv", "F/flan_schedule/scale.json"
    loss, gap = "Validation loss, epoch {}", "Aligned gap (pp), epoch {}"
    pilot = rows(f)
    for lr, arm, scale, a, b in (("1e-05", "s1", "1", "3.60 3.35 3.31", "−2.3 +1.0 −0.0"), ("1e-05", "sE", "12", "3.62 3.43 3.34", "+3.1 +6.0 +13.1"),
                                 ("2e-05", "s1", "1", "3.52 3.32 3.40", "+0.2 −0.1 +0.5"), ("2e-05", "sE", "12", "3.46 3.32 3.37", "+6.4 +8.3 +24.3"),
                                 ("5e-05", "s1", "1", "3.33 3.52 3.96", "−0.1 0.0 −0.9"), ("5e-05", "sE", "12", "3.34 3.53 4.04", "+4.0 +25.8 +37.2")):
        for e in (1, 2, 3):
            x = pick(pilot, lr=lr, scale_arm=arm, epochs=e)
            t.num(f"{lr} / scale {scale}", loss.format(e), a.split()[e - 1], x["natural_val_loss"], f)
            t.num(f"{lr} / scale {scale}", gap.format(e), b.split()[e - 1], 100 * float(x["gap_val_top1"]), f)
    row, g = "1e-04 / scale 1 (test set, 3 seeds)", "F/flan_schedule_first/contrasts.csv"
    t.dash(row, *[loss.format(e) for e in (1, 2, 3)])
    t.num(row, gap.format(1), "+0.3", 100 * float(pick(rows(g), contrast="aligned30_gap", metric="Top1_fraction")["mean"]), g)
    t.dash(row, gap.format(2), gap.format(3))
    x = js(s)["42"]
    t.num("Caption", "scale", "12", x["s"], s)
    t.num("Caption", "RMS of T5 word embeddings", "6.88", x["rms_t5_word_embedding"], s)
    t.num("Caption", "RMS of projected EEG", "0.57", x["rms_projected_natural_eeg"], s)
    passed = [100 * float(r["gap_val_top1"]) for r in pilot if r["gate_pass"] == "True"]
    failed = [100 * float(r["gap_val_top1"]) for r in pilot if r["gate_pass"] != "True"]
    assert min(passed) >= 20 > max(failed)
    t.note("Caption", "pass criterion (pp)", "20", f)
    return t.check(46)


def t25():
    t = Table("T25", "F", "BrainTranslator, 5 seeds: mean ± SD")
    items = rows("F/braintranslator/items_30ep.csv")
    for row, mode, v in (("EEG", "eeg", "4.11±1.63 1.35±0.43 7.67±1.95 2.05±0.24 7.6 71"), ("Shuffle", "shuffle", "3.01±1.90 1.66±0.78 6.73±4.02 2.20±0.29 16.6 63"),
                         ("Noise", "noise", "4.27±1.35 1.48±1.13 8.37±1.22 2.05±0.15 9.6 80"), ("Eye tracking", "eye", "3.48±0.72 1.13±0.35 7.94±1.31 2.39±0.40 47.4 33"),
                         ("Zero", "zero", "2.46±1.57 1.36±0.90 6.66±2.68 1.67±0.94 1.0 100")):
        v = v.split()
        for i, (folder, name) in enumerate(((BT5, "5 epochs"), (BT30, "30 epochs"))):
            m = runs(folder, mode)
            assert all(x["test_samples"] == 371 and x["candidates"] == 40 for x in m)
            t.pm(row, name + " BLEU-1", v[2 * i], [x["bleu1"] for x in m], folder)
            t.pm(row, name + " Top-1 (%)", v[2 * i + 1], [100 * x["retrieval_top1"] for x in m], folder)
        out = [Counter(r["output_id"] for r in items if r["input"] == mode and r["seed"] == str(s)) for s in SEEDS]
        t.num(row, "30 epochs Distinct", v[4], mean(len(c) for c in out), "F/braintranslator/items_30ep.csv")
        t.num(row, "30 epochs Mode (%)", v[5], mean(100 * max(c.values()) / sum(c.values()) for c in out), "F/braintranslator/items_30ep.csv")
    t.eq("Caption", "queries", "371", m[0]["test_samples"], BT30)
    t.eq("Caption", "candidates", "40", m[0]["candidates"], BT30)
    t.num("Caption", "chance (%)", "2.5", 100 * m[0]["chance_top1"], BT30)
    t.eq("Caption", "seeds", "5", len(m), BT30)
    return t.check(34)


def t26():
    t = Table("T26", "F", "BrainTranslator contrasts (EEG − input, BLEU-1) under two interval constructions")
    for row, mode, v in (("Shuffle", "shuffle", ("+1.10", "[−1.66, 3.86]", "[0.75, 1.46]", "+0.93", "[−4.39, 6.26]", "[0.29, 1.61]")),
                         ("Noise", "noise", ("−0.16", "[−2.64, 2.32]", "[−0.37, 0.04]", "−0.70", "[−3.44, 2.04]", "[−1.44, 0.03]")),
                         ("Eye tracking", "eye", ("+0.62", "[−1.98, 3.23]", None, "−0.27", "[−2.96, 2.42]", None))):
        row = "EEG − " + row
        for i, (folder, name) in enumerate(((BT5, "5 epochs"), (BT30, "30 epochs"))):
            g = [a["bleu1"] - b["bleu1"] for a, b in zip(runs(folder, "eeg"), runs(folder, mode))]
            half, src = T_DF4 * sd(g) / 5 ** 0.5, folder + "*/metrics.json"
            t.num(row, name + " Δ", v[3 * i], mean(g), src)
            t.ci(row, name + " Seeds CI", v[3 * i + 1], mean(g) - half, mean(g) + half, src)
            if v[3 * i + 2] is None:
                t.dash(row, name + " Sentences CI")
                continue
            src = folder + "bootstrap_paired_ci.csv"
            x = pick(rows(src), comparison="eeg-" + mode, metric="BLEU1")
            t.ci(row, name + " Sentences CI", v[3 * i + 2], x["CI_lower"], x["CI_upper"], src)
    t.eq("Caption", "seeds", "5", len(g), BT30)
    return t.check(19)


def t31():
    t = Table("T31", "F", "Size and direction of the injected code after the input projection, test split, means over seeds")
    for row, kind, ratio, cosine in (("BART / Aligned / 1", "aligned01", "1.81", "1.00"), ("BART / Aligned / 3", "aligned03", "3.16", "1.00"), ("BART / Aligned / 10", "aligned10", "5.99", "1.00"),
                                     ("BART / Aligned / 30", "aligned30", "11.76", "1.00"), ("BART / Random / 30", "random30", "7.78", "0.00")):
        r, c, src = bart_delivery(kind)
        t.num(row, "RMS ratio", ratio, mean(r), src)
        t.num(row, "Cosine", cosine, mean(c), src)
    for scale, rho, name, ratio in ((1, "0.1", "10", "0.04"), (1, "0.3", "30", "0.09"), (12, "0.1", "10", "0.52"), (12, "0.3", "30", "1.02")):
        r, c, src = flan_delivery(rho, scaled=scale == 12)
        t.num(f"Flan-T5, scale {scale} / Aligned / {name}", "RMS ratio", ratio, mean(r), src)
        t.num(f"Flan-T5, scale {scale} / Aligned / {name}", "Cosine", "1.00", mean(c), src)
    return t.check(18)
