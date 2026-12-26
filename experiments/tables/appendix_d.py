"""Tables 9-12: listening EEG."""
import re

from ..lib import Table, js, mean, pick, rows
from paths import REPO

LT = "D/listening_templates/"
LD = "D/learned_decoder/"
RULES = "D/decision_rules/results.csv"
SEEDS_R4 = (20261208, 20261209, 20261210)


def t09():
    t = Table("T09", "D", "Listening EEG, template retrieval top-1 (%) among 12 segments")
    spec = {
        "Raw EEG": ("fixed.raw.top1", "14.00 14.00 11.05 11.05"),
        "Residual EEG": ("fixed.residual.top1", "12.25 12.93 9.97 10.32"),
        "Acoustic prediction": ("fixed.prediction_only.top1", "92.2 97.2 87.4 87.1"),
        "Shuffled EEG": ("controls.shuffled_raw_subject_top1.mean", "8.34 8.34 8.35 8.35"),
        "Subtract → shuffle": ("controls.post_subtraction_shuffle_subject_top1.mean", "8.37 8.36 8.34 8.34"),
        "Shuffle → subtract": ("controls.pre_shuffle_then_subtract_subject_top1.mean", "9.46 9.26 9.13 9.09"),
        "Noise": ("controls.noise_only_subject_top1.mean", "8.34 8.34 8.38 8.38"),
        "Noise − prediction": ("controls.noise_minus_prediction_subject_top1.mean", "41.2 34.3 34.4 31.6"),
        "Residual − (shuffle → subtract)": ("corrected_top1.mean", "2.80 3.67 0.84 1.23")}
    ci = ["[2.05, 3.61]", "[2.91, 4.46]", "[0.35, 1.34]", "[0.81, 1.67]"]
    for i, (d, feats) in enumerate((("fwd", "extended"), ("fwd", "basic"), ("rev", "extended"), ("rev", "basic"))):
        f = f"{LT}P1/{d}/{feats}/summary.json"
        x, col = js(f)["all"], ("Forward" if d == "fwd" else "Reversed") + " / " + feats.capitalize()
        for row, (key, v) in spec.items():
            y = x
            for k in key.split("."):
                y = y[k]
            t.num(row, col, v.split()[i], 100 * y, f)
        t.ci("95% CI", col, ci[i], *[100 * q for q in x["corrected_top1"]["ci95_conditional"]], f)
        if feats == "extended":
            t.eq("Caption", "listeners " + d, "19" if d == "fwd" else "10", x["corrected_top1"]["n"], f)
    t.eq("Caption", "candidates", "12", x["fixed"]["raw"]["candidate_count"], f)
    t.num("Caption", "chance (%)", "8.33", 100 / x["fixed"]["raw"]["candidate_count"], f)
    return t.check(44)


def t10():
    t = Table("T10", "D", "Listening EEG, learned contrastive decoder, top-1 (%)")
    src = LD + "fold*_seed*/summary.json"
    d = {(f, s): js(f"{LD}fold{f}_seed{s}/summary.json")[str(s)] for f in (1, 2) for s in SEEDS_R4}
    for row, k, a, b, m in (("Raw EEG", "raw", "8.43", "8.69", "8.56±0.83"), ("Shuffled EEG", "shuffled", "8.75", "8.48", "8.62±0.65"),
                            ("Shuffle, refit", "refit", "8.97", "8.38", "8.68±0.70"), ("Shuffle → subtract", "subtract", "12.41", "8.40", "10.40±2.43"),
                            ("Residual EEG", "actual_residual", "12.27", "8.56", "10.41±2.16"), ("Acoustic prediction", "prediction_only", "17.14", "20.89", "19.02±2.51")):
        v = {f: [100 * d[f, s][k]["test"]["12"]["top1"] for s in SEEDS_R4] for f in (1, 2)}
        t.num(row, "Fold 1", a, mean(v[1]), src)
        t.num(row, "Fold 2", b, mean(v[2]), src)
        t.pm(row, "Mean ± SD", m, v[1] + v[2], src)
    k = js(f"{LD}fold1_seed20261208/settings.json")["args"]["primary_k"]
    t.eq("Caption", "candidates", "12", k, LD + "fold1_seed20261208/settings.json")
    t.num("Caption", "chance (%)", "8.33", 100 / k, LD + "fold1_seed20261208/settings.json")
    t.eq("Caption", "folds", "2", len({f for f, _ in d}), src)
    t.eq("Caption", "seeds", "3", len({s for _, s in d}), src)
    return t.check(22)


def t11():
    t = Table("T11", "D", "Listening EEG, nested comparison: held-out ΔR² (×10⁻⁴)")
    f = {"Forward": LT + "P2/fwd/summary.json", "Reversed": LT + "P2/rev/summary.json"}
    e = LT + "E1/summary.json"
    for name, key, spec, p in (
            ("Other listeners", "ZA", (("EEG", "real", "9.77*", "[6.81, 13.03]", "1.60*", "[0.19, 2.70]"), ("Noise", "noise", "−0.09", "[−0.09, −0.08]", "−0.10", "[−0.10, −0.09]")), "0.012"),
            ("Language regressors", "ZB", (("EEG", "real", "0.95*", "[0.59, 1.32]", "0.11", "[−0.15, 0.39]"), ("Noise", "noise", "−0.20", "[−0.20, −0.19]", "−0.20", "[−0.21, −0.19]")), "0.070")):
        for inp, cond, a, ca, b, cb in spec:
            row = f"{name} / {inp}"
            for d, v, ci in (("Forward", a, ca), ("Reversed", b, cb)):
                x = js(f[d])[key][cond]
                t.num(row, d + " ΔR²", v, 1e4 * x["mean"], f[d])
                t.ci(row, d + " 95% CI", ci, *[1e4 * z for z in x["ci95_conditional"]], f[d])
            if cond == "real":
                t.num(row, "p", p, js(e)["P2/" + key]["holm_p_conditional"], e)
            else:
                t.dash(row, "p")
    for row, d, rho, v in (("Injected, shared 0.1% / EEG", "shared", 0.001, "2.26"), ("Injected, mixed 0.1% / EEG", "heterogeneous", 0.001, "1.30"),
                           ("Injected, shared 0.3% / EEG", "shared", 0.003, "14.4")):
        g = f"D/nested_calibration/{d}/results.csv"
        x = pick([r for r in rows(g) if float(r["rho"]) == rho], method="ZA_delta_r2")
        t.num(row, "Forward ΔR²", v, 1e4 * float(x["gain"]), g)
        t.dash(row, "Forward 95% CI", "Reversed ΔR²", "Reversed 95% CI", "p")
    src = "listening/audio.py"
    n = re.search(r"S\.shape\[1\]==(\d+)", (REPO / src).read_text())[1]
    t.eq("Caption", "acoustic features", "38", n, src)
    return t.check(36)


def t12():
    t = Table("T12", "D", "Decision rules, full counts")
    y, boot, perm = rows(RULES), "detected_subject_boot", "detected_mc"
    for row, method, rule, k, ci, hits in (
            ("Nested / ΔR², orth.", "ZA_perp_delta_r2", boot, "0", "[0.0, 2.4]", "50 50 50 50"),
            ("Nested / ΔR²", "ZA_delta_r2", boot, "0", "[0.0, 2.4]", "50 50 50 50"),
            ("Nested / channel mean, orth.", "ZA_perp_channel_mean_delta", boot, "0", "[0.0, 2.4]", "50 50 50 50"),
            ("Nested / channel mean", "ZA_channel_mean_delta", boot, "0", "[0.0, 2.4]", "50 50 50 50"),
            ("Floor-corrected / donor permutation / calibrated", "floor_cal", perm, "7", "[1.9, 9.4]", "25 50 50 50"),
            ("Floor-corrected / donor permutation / fixed", "floor_fixed", perm, "4", "[0.7, 6.7]", "37 50 50 50"),
            ("Floor-corrected / subject bootstrap / calibrated", "floor_cal", boot, "24", "[10.5, 22.9]", "38 50 50 50"),
            ("Floor-corrected / subject bootstrap / fixed", "floor_fixed", boot, "14", "[5.2, 15.2]", "40 50 50 50"),
            ("Subtract / subject bootstrap / calibrated", "raw_subtract_cal", boot, "45", "[22.8, 38.0]", "42 50 50 50"),
            ("Subtract / subject bootstrap / fixed", "raw_subtract_fixed", boot, "4", "[0.7, 6.7]", "21 50 50 50")):
        if row.startswith("Nested"):
            t.dash(row, "τ")
        a = pick(y, rho="0.0", method=method, rule=rule)
        t.eq(row, "False alarms (/150)", k, a["detected"], RULES)
        t.ci(row, "95% CI (%)", ci, 100 * float(a["ci_low"]), 100 * float(a["ci_high"]), RULES)
        for rho, dose, v in zip(("0.001", "0.003", "0.01", "0.03"), ("0.1%", "0.3%", "1%", "3%"), hits.split()):
            b = pick(y, rho=rho, method=method, rule=rule)
            t.eq(row, f"Detected (/50), {dose}", v, b["detected"], RULES)
    t.eq("Caption", "null data sets", "150", a["n"], RULES)
    t.eq("Caption", "injected data sets", "50", b["n"], RULES)
    return t.check(66)
