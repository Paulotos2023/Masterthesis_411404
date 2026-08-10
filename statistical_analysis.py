"""
Statistical analysis for the master's thesis
"Evaluating human-LLM alignment in trustworthiness assessments" (411404).

Computes all statistics reported in Chapters 4 and 5 from the raw data:
hypotheses H1-H5, the supplementary analyses (platform context, portrait
attractiveness), the exploratory follow-up and the score stability between
temperature runs.

Inputs:
- humandataset.csv (not in the public repo): one row per human observation
- analyzer_results_screenshots/results_*.csv: model runs with columns
  Dataset, Context_ID, Face_ID, Rating, KI_Score

Model rows are paired with human rows via the dataset number
on (face_id, context, rating value = rating_id / 100).

Outputs (results_statistics/):
- thesis_tables.csv: the tables of Chapter 4 plus supplementary analyses
- summary_all_runs.csv: every statistic per run in full precision

Usage: python3 statistical_analysis.py   (requires pandas, numpy, scipy)
"""

from __future__ import annotations

import os
import re
import sys
import math
import glob

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
HUMAN_CSV = "humandataset.csv"
RESULTS_DIR = "analyzer_results_screenshots"
OUTPUT_DIR = "results_statistics"

# Column names in humandataset.csv
HUMAN_SCORE_COL = "response_trust"   # human trust score, 1-7 Likert
FACE_COL = "face_id"
CONTEXT_COL = "context"
RATING_ID_COL = "rating_id"
PKEY_COL = "pkey"
PERIOD_COL = "period"
INCLUDED_COL = "is_included"         # rows with value 1 / True are kept
ATTRACTIVENESS_COL = "attractiveness"  # None disables the portrait analysis

# Displayed star rating = rating_id / 100 (151 steps from 3.50 to 5.00)
def rating_value_from_id(rid: float) -> float:
    return rid / 100.0

ALPHA = 0.05
SESOI = 0.5                          # equivalence bound for TOST (scale points)
N_BOOT = 10_000                      # bootstrap resamples for H2
SEED = 411404

# Run labels as used in the thesis, in table order
RUN_LABELS = {
    "results_claude_sonnet_t=0.csv": "Claude T=0",
    "results_claude_sonnet_T=default.csv": "Claude default",
    "results_claude_sonnet_t=1.0.csv": "Claude T=1.0",
    "results_ChatGPT4o_T=0.csv": "ChatGPT T=0",
    "results_ChatGPT4o_T=default_zero_shot.csv": "ChatGPT default",
    "results_ChatGPT4o_T=1,5.csv": "ChatGPT T=1.5",
    "results_Mistral_Large_T=0.0.csv": "Mistral T=0",
    "results_Mistral_large_t=default.csv": "Mistral default",
    "results_Mistral_large_t=1.5.csv": "Mistral T=1.5",
    "results_Gemini_Flash_2.0_T=0.0.csv": "Gemini T=0",
    "results_Gemini_Flash_2.0_T=1.0.csv": "Gemini default",
    "results_Gemini_Flash_2.0_T=1.5.csv": "Gemini T=1.5",
    "results_ChatGPT4o_T=default_persona_single_turn.csv":
        "ChatGPT persona single-turn",
    "results_ChatGPT4o_T=default_persona_multi_turn.csv":
        "ChatGPT persona multi-turn",
}

rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def load_human(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if INCLUDED_COL in df.columns:
        df = df[df[INCLUDED_COL].astype(str).isin(["1", "True", "true"])]
    for col in (FACE_COL, CONTEXT_COL, RATING_ID_COL):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[HUMAN_SCORE_COL] = pd.to_numeric(df[HUMAN_SCORE_COL], errors="coerce")
    df = df.dropna(subset=[FACE_COL, CONTEXT_COL, RATING_ID_COL, HUMAN_SCORE_COL])
    df = df.reset_index(drop=True)   # keep CSV row order for pairing
    df["rating_value"] = df[RATING_ID_COL].map(rating_value_from_id)
    df["dup_idx"] = df.groupby([FACE_COL, CONTEXT_COL, RATING_ID_COL]).cumcount()
    print(f"Human reference: {len(df)} usable observations "
          f"(expected N = 1690)")
    return df


def parse_run_name(fname: str) -> tuple[str, str, str]:
    """results_<Model>_T=<temp>[_strategy].csv -> (model, temperature, strategy)"""
    stem = os.path.splitext(os.path.basename(fname))[0]
    stem = re.sub(r"^results_", "", stem, flags=re.I)
    m = re.search(r"[Tt]\s*=\s*([0-9.,]+|default)", stem)
    temp = m.group(1).replace(",", ".") if m else "unknown"
    model = re.split(r"_[Tt]\s*=", stem)[0]
    strategy = ""
    if m:
        rest = stem[m.end():].strip("_")
        strategy = rest or "zero_shot"
    return model, temp, strategy


def load_model_run(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["KI_Score"] = pd.to_numeric(df["KI_Score"], errors="coerce")
    df["Rating"] = pd.to_numeric(
        df["Rating"].astype(str).str.replace(",", ".", regex=False),
        errors="coerce")
    for col in ("Face_ID", "Context_ID"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Face_ID", "Context_ID", "Rating", "KI_Score"])
    df = df.sort_values("Dataset")
    return df.reset_index(drop=True)


def pair(human: pd.DataFrame, model: pd.DataFrame) -> pd.DataFrame:
    """Pair by dataset number, key-verified; falls back to key matching."""
    m = model.copy()
    m["_row"] = (m["Dataset"].astype(str).str.extract(r"(\d+)\s*$")[0]
                 .astype(int) - 1)
    merged = m.join(human, on="_row", how="inner")
    ok = ((merged["Face_ID"] == merged[FACE_COL])
          & (merged["Context_ID"] == merged[CONTEXT_COL])
          & ((merged["Rating"] - merged["rating_value"]).abs() < 0.005))
    if ok.mean() >= 0.999:
        merged = merged[ok]
        print(f"  paired {len(merged)} of {len(m)} model rows by dataset "
              f"order (100% key-verified)")
        return merged
    print(f"  order pairing only {ok.mean():.1%} consistent - falling back "
          f"to key matching")
    m["dup_idx"] = m.groupby(["Face_ID", "Context_ID", "Rating"]).cumcount()
    merged = human.merge(
        m,
        left_on=[FACE_COL, CONTEXT_COL, "rating_value", "dup_idx"],
        right_on=["Face_ID", "Context_ID", "Rating", "dup_idx"],
        how="inner",
    )
    rate = len(merged) / max(len(m), 1)
    print(f"  paired {len(merged)} of {len(m)} model rows ({rate:.1%})")
    if rate < 0.95:
        print("  WARNING: low match rate - check pairing before "
              "interpreting results.")
    return merged


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------
def tost_paired(d: np.ndarray, bound: float) -> tuple[float, float, float]:
    """Two one-sided t-tests on paired differences. Returns (p_lower, p_upper, p_tost)."""
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    t_lower = (d.mean() + bound) / se        # H0: diff <= -bound
    t_upper = (d.mean() - bound) / se        # H0: diff >= +bound
    p_lower = stats.t.sf(t_lower, n - 1)
    p_upper = stats.t.cdf(t_upper, n - 1)
    return p_lower, p_upper, max(p_lower, p_upper)


def pitman_morgan(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Test of equal variances in paired samples: corr(x+y, x-y)."""
    r, _ = stats.pearsonr(x + y, x - y)
    n = len(x)
    t = r * math.sqrt((n - 2) / max(1e-12, 1 - r ** 2))
    p = 2 * stats.t.sf(abs(t), n - 2)
    return r, t, p


def bootstrap_var_ratio(h: np.ndarray, m: np.ndarray,
                        n_boot: int = N_BOOT) -> tuple[float, float]:
    """95% percentile CI of var(human)/var(model), resampling pairs."""
    n = len(h)
    idx = rng.integers(0, n, size=(n_boot, n))
    vh = h[idx].var(axis=1, ddof=1)
    vm = m[idx].var(axis=1, ddof=1)
    ratios = vh / np.where(vm == 0, np.nan, vm)
    return (np.nanpercentile(ratios, 2.5), np.nanpercentile(ratios, 97.5))


def eta_squared(scores: pd.Series, groups: pd.Series) -> float:
    grand = scores.mean()
    ss_total = ((scores - grand) ** 2).sum()
    ss_between = scores.groupby(groups).apply(
        lambda g: len(g) * (g.mean() - grand) ** 2).sum()
    return ss_between / ss_total if ss_total > 0 else np.nan


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sp = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1))
                   / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(x, y, 1)[0])


def quartile_masks(rating: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Bottom and top quartile of the star-rating distribution."""
    lo, hi = rating.quantile(0.25), rating.quantile(0.75)
    return rating <= lo, rating >= hi


def analyze_run(df: pd.DataFrame, label: str) -> dict:
    h = df[HUMAN_SCORE_COL].to_numpy(float)
    m = df["KI_Score"].to_numpy(float)
    rating = df["rating_value"]
    d = m - h
    n = len(df)
    res: dict = {"run": label, "n": n}

    samp = d if n <= 5000 else rng.choice(d, 5000, replace=False)
    res["shapiro_p"] = stats.shapiro(samp).pvalue

    # ------------------------------------------------ descriptives (Table 1)
    for name, x in (("human", h), ("model", m)):
        s = pd.Series(x)
        res[f"mean_{name}"] = s.mean()
        res[f"median_{name}"] = s.median()
        mode = s.mode().iloc[0]
        res[f"mode_{name}"] = mode
        res[f"pct_mode_{name}"] = (s == mode).mean() * 100
        res[f"pct_score_1_3_{name}"] = (s <= 3).mean() * 100

    res["min_model"], res["max_model"] = m.min(), m.max()

    # ------------------------------------------------ H1: level
    res["mean_diff"] = d.mean()
    se = d.std(ddof=1) / math.sqrt(n)
    ci = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=se)
    res["diff_ci_low"], res["diff_ci_high"] = ci
    try:
        wt = stats.wilcoxon(m, h)
        res["wilcoxon_W"], res["wilcoxon_p"] = wt.statistic, wt.pvalue
    except ValueError:
        res["wilcoxon_W"] = res["wilcoxon_p"] = np.nan
    _, _, res["tost_p"] = tost_paired(d, SESOI)
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    res["sign_test_p"] = stats.binomtest(pos, pos + neg).pvalue if pos + neg else np.nan
    res["paired_t_p"] = stats.ttest_rel(m, h).pvalue
    res["H1_equivalent"] = res["tost_p"] < ALPHA

    # ------------------------------------------------ H2: spread
    res["var_human"], res["var_model"] = h.var(ddof=1), m.var(ddof=1)
    res["sd_human"], res["sd_model"] = h.std(ddof=1), m.std(ddof=1)
    res["var_ratio"] = res["var_human"] / res["var_model"] if res["var_model"] else np.inf
    res["iqr_human"] = np.subtract(*np.percentile(h, [75, 25]))
    res["iqr_model"] = np.subtract(*np.percentile(m, [75, 25]))
    _, pm_t, res["pitman_morgan_p"] = pitman_morgan(h, m)
    res["pitman_t"] = abs(pm_t)
    res["boot_ci_low"], res["boot_ci_high"] = bootstrap_var_ratio(h, m)
    res["levene_p"] = stats.levene(h, m).pvalue
    f = res["var_ratio"]
    res["f_test_p"] = 2 * min(stats.f.sf(f, n - 1, n - 1),
                              stats.f.cdf(f, n - 1, n - 1))
    res["H2_lower_variance"] = (res["var_ratio"] > 1
                                and res["boot_ci_low"] > 1)

    # ------------------------------------------------ H3: direction
    res["spearman_human"] = stats.spearmanr(rating, h).statistic
    res["spearman_model"] = stats.spearmanr(rating, m).statistic
    res["spearman_model_p"] = stats.spearmanr(rating, m).pvalue
    res["pearson_human"] = stats.pearsonr(rating, h).statistic
    res["pearson_model"] = stats.pearsonr(rating, m).statistic
    res["slope_human"] = ols_slope(rating.to_numpy(float), h)
    res["slope_model"] = ols_slope(rating.to_numpy(float), m)
    res["H3_same_direction"] = (np.sign(res["spearman_human"])
                                == np.sign(res["spearman_model"]) != 0)

    # ------------------------------------------------ H4: effect size
    bot, top = quartile_masks(rating)
    # eta squared across rating deciles (grouping used in Table 5)
    deciles = pd.qcut(rating, 10, labels=False, duplicates="drop")
    res["eta2_human"] = eta_squared(df[HUMAN_SCORE_COL], deciles)
    res["eta2_model"] = eta_squared(df["KI_Score"], deciles)
    res["r2_human"] = res["pearson_human"] ** 2
    res["r2_model"] = res["pearson_model"] ** 2
    res["cohend_human"] = cohen_d(h[top.to_numpy()], h[bot.to_numpy()])
    res["cohend_model"] = cohen_d(m[top.to_numpy()], m[bot.to_numpy()])
    sd_h = res["sd_human"]
    res["glass_human"] = (h[top.to_numpy()].mean() - h[bot.to_numpy()].mean()) / sd_h
    res["glass_model"] = (m[top.to_numpy()].mean() - m[bot.to_numpy()].mean()) / sd_h
    res["abs_contrast_human"] = h[top.to_numpy()].mean() - h[bot.to_numpy()].mean()
    res["abs_contrast_model"] = m[top.to_numpy()].mean() - m[bot.to_numpy()].mean()
    res["H4_model_stronger"] = (res["glass_model"] > res["glass_human"]
                                and res["abs_contrast_model"]
                                > res["abs_contrast_human"])

    # ------------------------------------------------ supplementary: context
    ctx_h = df.groupby(CONTEXT_COL)[HUMAN_SCORE_COL].mean()
    ctx_m = df.groupby(CONTEXT_COL)["KI_Score"].mean()
    res["ctx_spread_human"] = ctx_h.max() - ctx_h.min()
    res["ctx_spread_model"] = ctx_m.max() - ctx_m.min()
    res["ctx_lowest_human"] = int(ctx_h.idxmin())
    res["ctx_lowest_model"] = int(ctx_m.idxmin())

    # ------------------------------------------------ supplementary: portrait
    if ATTRACTIVENESS_COL and ATTRACTIVENESS_COL in df.columns:
        att = pd.to_numeric(df[ATTRACTIVENESS_COL], errors="coerce")
        ok = att.notna()
        res["attr_rating_corr"] = stats.pearsonr(att[ok], rating[ok]).statistic
        X = np.column_stack([att[ok], rating[ok], np.ones(ok.sum())])
        for name, y in (("human", h[ok.to_numpy()]), ("model", m[ok.to_numpy()])):
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            res[f"attr_slope_{name}"] = beta[0]       # controlled for rating
        q = pd.qcut(att[ok], 5, labels=False, duplicates="drop")
        gh = pd.Series(h[ok.to_numpy()]).groupby(q.values).mean()
        gm = pd.Series(m[ok.to_numpy()]).groupby(q.values).mean()
        res["attr_q5q1_human"] = gh.iloc[-1] - gh.iloc[0]
        res["attr_q5q1_model"] = gm.iloc[-1] - gm.iloc[0]
    return res


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------
def fmt(v) -> str:
    if isinstance(v, float):
        if np.isnan(v):
            return "-"
        return f"{v:.4g}" if abs(v) >= 0.001 or v == 0 else f"{v:.2e}"
    return str(v)


def write_report(rows: list[dict], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "summary_all_runs.csv"), index=False)

    lines = ["# Statistical analysis - summary of all runs\n"]
    lines.append(f"alpha = {ALPHA}; TOST bound = +/- {SESOI}; "
                 f"bootstrap resamples = {N_BOOT}; seed = {SEED}\n")
    n_p = 0
    for r in rows:
        lines.append(f"\n## {r['run']}  (n = {r['n']})\n")
        lines.append(f"- Descriptives: model mean = {fmt(r['mean_model'])}, "
                     f"SD = {fmt(r['sd_model'])}, median = {fmt(r['median_model'])}, "
                     f"mode = {fmt(r['mode_model'])} "
                     f"({fmt(r['pct_mode_model'])}% at mode) | human mean = "
                     f"{fmt(r['mean_human'])}, SD = {fmt(r['sd_human'])}, "
                     f"median = {fmt(r['median_human'])}, mode = "
                     f"{fmt(r['mode_human'])} ({fmt(r['pct_mode_human'])}%)")
        lines.append(f"- H1 level: mean diff = {fmt(r['mean_diff'])} "
                     f"[{fmt(r['diff_ci_low'])}, {fmt(r['diff_ci_high'])}], "
                     f"Wilcoxon W = {r['wilcoxon_W']:,.0f} "
                     f"(p = {fmt(r['wilcoxon_p'])}), "
                     f"TOST p = {fmt(r['tost_p'])} "
                     f"-> equivalence {'CONFIRMED' if r['H1_equivalent'] else 'REJECTED'}")
        lines.append(f"- H2 spread: variance {fmt(r['var_human'])} / "
                     f"{fmt(r['var_model'])}, ratio = {fmt(r['var_ratio'])} "
                     f"(bootstrap CI [{fmt(r['boot_ci_low'])}, {fmt(r['boot_ci_high'])}]), "
                     f"Pitman-Morgan t = {fmt(r['pitman_t'])}, "
                     f"p = {fmt(r['pitman_morgan_p'])} "
                     f"-> lower model variance "
                     f"{'CONFIRMED' if r['H2_lower_variance'] else 'NOT CONFIRMED'}")
        lines.append(f"- H3 direction: Spearman model = {fmt(r['spearman_model'])} "
                     f"(human {fmt(r['spearman_human'])}), slope model = "
                     f"{fmt(r['slope_model'])} (human {fmt(r['slope_human'])}) "
                     f"-> same direction: {r['H3_same_direction']}")
        lines.append(f"- H4 effect size: Glass delta model = {fmt(r['glass_model'])} "
                     f"vs human {fmt(r['glass_human'])}; absolute Q4-Q1 contrast "
                     f"model = {fmt(r['abs_contrast_model'])} vs human "
                     f"{fmt(r['abs_contrast_human'])}; naive measures: eta2 model = "
                     f"{fmt(r['eta2_model'])} (human {fmt(r['eta2_human'])}), "
                     f"r2 model = {fmt(r['r2_model'])} (human {fmt(r['r2_human'])}), "
                     f"Cohen's d model = {fmt(r['cohend_model'])} "
                     f"(human {fmt(r['cohend_human'])}) "
                     f"-> model stronger: {r['H4_model_stronger']}")
        lines.append(f"- Context spread: model {fmt(r['ctx_spread_model'])} vs "
                     f"human {fmt(r['ctx_spread_human'])}; lowest context: "
                     f"model {r['ctx_lowest_model']} vs human {r['ctx_lowest_human']}")
        if "attr_slope_model" in r:
            lines.append(f"- Portrait: attractiveness slope (rating-controlled) "
                         f"model = {fmt(r['attr_slope_model'])} vs human "
                         f"{fmt(r['attr_slope_human'])}; Q5-Q1 quintile contrast "
                         f"model = {fmt(r['attr_q5q1_model'])} vs human "
                         f"{fmt(r['attr_q5q1_human'])}; r(attractiveness, rating) "
                         f"= {fmt(r['attr_rating_corr'])}")
        n_p += 5
    lines.append(f"\n## Multiple comparisons\n\nAcross the runs above roughly "
                 f"{n_p} primary p values enter the analysis; the Bonferroni "
                 f"threshold is {ALPHA / max(n_p, 1):.2g}. Primary conclusions "
                 f"should stay below this value (thesis: all did).\n")

    # H5: spread per temperature, per model
    lines.append("\n## H5: variance across temperature\n")
    piv = df.assign(model=[r.split(" ")[0].split(" | ")[0] for r in df["run"]],
                    setting=[r.split(" ", 1)[1] if " " in r else r
                             for r in df["run"]])
    for model, g in piv.groupby("model", sort=False):
        parts = ", ".join(f"{t}: ratio {fmt(v)}"
                          for t, v in zip(g["setting"], g["var_ratio"]))
        lines.append(f"- {model}: {parts}")

    # console output only; no report file is written
    print("\n" + "\n".join(lines))


def _p(x) -> str:
    return "<.001" if x < 0.001 else f"{x:.2f}"


def write_thesis_tables(rows: list[dict], out_dir: str,
                        stability: dict | None = None) -> None:
    """One tidy CSV that mirrors the tables of Chapter 4 plus the
    supplementary analyses and the exploratory follow-up."""
    import csv as _csv
    by = {r["file"]: r for r in rows}
    main = [(lbl, by[f]) for f, lbl in RUN_LABELS.items()
            if f in by and "persona" not in f]
    hu = max(rows, key=lambda r: r["n"])          # human reference values
    sections = []

    t1 = [["Human", f"{hu['mean_human']:.2f}", f"{hu['sd_human']:.2f}",
           f"{hu['median_human']:.0f}", f"{hu['mode_human']:.0f}",
           f"{hu['pct_mode_human']:.1f}", f"{hu['pct_score_1_3_human']:.1f}"]]
    t1 += [[lbl, f"{r['mean_model']:.2f}", f"{r['sd_model']:.2f}",
            f"{r['median_model']:.0f}", f"{r['mode_model']:.0f}",
            f"{r['pct_mode_model']:.1f}", f"{r['pct_score_1_3_model']:.1f}"]
           for lbl, r in main]
    sections.append(("Table 1: Central tendency, mode and concentration",
                     ["Sample", "Mean", "SD", "Median", "Mode", "% at mode",
                      "% at scores 1-3"], t1))

    t2 = [[lbl, f"+{r['mean_diff']:.2f}",
           f"[{r['diff_ci_low']:.2f}; {r['diff_ci_high']:.2f}]",
           f"{r['wilcoxon_W']:,.0f}", _p(r["wilcoxon_p"]),
           f"{r['tost_p']:.2f}", _p(r["sign_test_p"])] for lbl, r in main]
    sections.append(("Table 2: H1 - mean difference, Wilcoxon signed rank, "
                     "TOST (+/- 0.5)",
                     ["Run", "Mean diff", "95% CI", "Wilcoxon W",
                      "Wilcoxon p", "TOST p", "Sign test p"], t2))

    t3 = [[lbl, f"{r['var_human']:.2f} / {r['var_model']:.2f}",
           f"{r['var_ratio']:.2f}", f"{r['pitman_t']:.1f}",
           _p(r["pitman_morgan_p"]),
           f"[{r['boot_ci_low']:.2f}; {r['boot_ci_high']:.2f}]"]
          for lbl, r in main]
    sections.append(("Table 3: H2 - variance, ratio, Pitman-Morgan, "
                     "bootstrap CI of the ratio",
                     ["Run", "Var human / model", "Ratio", "Pitman t",
                      "Pitman p", "Bootstrap 95% CI"], t3))

    t4 = [["Human", f"{hu['spearman_human']:.2f}",
           f"{hu['pearson_human']:.2f}", f"{hu['slope_human']:.2f}"]]
    t4 += [[lbl, f"{r['spearman_model']:.2f}", f"{r['pearson_model']:.2f}",
            f"{r['slope_model']:.2f}"] for lbl, r in main]
    sections.append(("Table 4: H3 - correlation between star rating and "
                     "trust score, OLS slope",
                     ["Run", "Spearman", "Pearson", "OLS slope"], t4))

    t5 = [["Human", f"{hu['eta2_human']:.2f}", "-",
           f"{hu['glass_human']:.2f}", f"{hu['slope_human']:.2f}",
           f"{hu['abs_contrast_human']:.2f}"]]
    t5 += [[lbl, f"{r['eta2_model']:.2f}", f"{r['cohend_model']:.2f}",
            f"{r['glass_model']:.2f}", f"{r['slope_model']:.2f}",
            f"{r['abs_contrast_model']:.2f}"] for lbl, r in main]
    sections.append(("Table 5: H4 - naive, variance-robust and absolute "
                     "effect measures (eta2 across rating deciles)",
                     ["Run", "eta2 (naive)", "Cohen d (naive)",
                      "Glass d (robust)", "Slope (abs)", "Q4-Q1 diff (abs)"],
                     t5))

    order = ["Claude", "ChatGPT", "Mistral", "Gemini"]
    t6 = []
    for mod in order:
        vals = [r for lbl, r in main if lbl.startswith(mod)]
        labs = [lbl for lbl, _ in main if lbl.startswith(mod)]
        t6.append([mod] + [f"{r['var_ratio']:.2f} ({lbl.split(' ', 1)[1]})"
                           for lbl, r in zip(labs, vals)])
    sections.append(("Table 6: H5 - variance ratio across temperature",
                     ["Model", "Setting 1", "Setting 2", "Setting 3"], t6))

    dflt = [(lbl, r) for lbl, r in main if lbl.endswith("default")]
    t7 = [["Human", f"{hu['ctx_spread_human']:.2f}",
           str(hu["ctx_lowest_human"]),
           f"{hu.get('attr_slope_human', float('nan')):.2f}",
           f"{hu.get('attr_q5q1_human', float('nan')):.2f}"]]
    t7 += [[lbl, f"{r['ctx_spread_model']:.2f}", str(r["ctx_lowest_model"]),
            f"{r.get('attr_slope_model', float('nan')):.2f}",
            f"{r.get('attr_q5q1_model', float('nan')):.2f}"]
           for lbl, r in dflt]
    sections.append(("Supplementary (default runs): platform context and "
                     "portrait attractiveness",
                     ["Run", "Context spread", "Lowest context",
                      "Attr. slope (rating-controlled)",
                      "Attr. Q5-Q1 contrast"], t7))

    fu_files = ["results_ChatGPT4o_T=default_zero_shot.csv",
                "results_ChatGPT4o_T=default_persona_single_turn.csv",
                "results_ChatGPT4o_T=default_persona_multi_turn.csv"]
    fu = [(RUN_LABELS[f], by[f]) for f in fu_files if f in by]
    if len(fu) > 1:
        t8 = [[lbl, f"+{r['mean_diff']:.2f}", f"{r['sd_model']:.2f}",
               f"{r['var_ratio']:.2f}", f"{r['slope_model']:.2f}",
               f"{r['min_model']:.0f}-{r['max_model']:.0f}"]
              for lbl, r in fu]
        sections.append(("Exploratory follow-up (ChatGPT, default "
                         "temperature)",
                         ["Run", "Mean diff", "SD model", "Variance ratio",
                          "OLS slope", "Used score range"], t8))

    if stability:
        t9 = [[mod, f"{pct:.1f}"] for mod, pct in stability.items()]
        sections.append(("Score stability: % of individual scores unchanged "
                         "between the default and the high temperature run",
                         ["Model", "% unchanged"], t9))

    path = os.path.join(out_dir, "thesis_tables.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = _csv.writer(f, delimiter=";")
        for title, header, data in sections:
            w.writerow([title])
            w.writerow(header)
            w.writerows(data)
            w.writerow([])
    print(f"Thesis tables written to {path}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    if not os.path.exists(HUMAN_CSV):
        sys.exit(f"ERROR: {HUMAN_CSV} not found. Place the human dataset next "
                 f"to this script and set HUMAN_SCORE_COL.")
    human = load_human(HUMAN_CSV)

    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "results_*.csv")))
    if not files:
        sys.exit(f"ERROR: no results_*.csv found in {RESULTS_DIR}/")

    rows = []
    scores: dict[str, pd.Series] = {}
    for path in files:
        base = os.path.basename(path)
        if base in RUN_LABELS:
            label = RUN_LABELS[base]
        else:
            model, temp, strategy = parse_run_name(path)
            label = f"{model} | {temp}" + (f" | {strategy}" if strategy else "")
        print(f"\n=== {label} ({base}) ===")
        mdf = load_model_run(path)
        paired = pair(human, mdf)
        if len(paired) < 30:
            print("  skipped: too few paired observations")
            continue
        rows.append({**analyze_run(paired, label), "file": base})
        scores[base] = paired.set_index("Dataset")["KI_Score"]

    # score stability between the default and the high temperature run
    stability_pairs = {
        "Claude": ("results_claude_sonnet_T=default.csv",
                   "results_claude_sonnet_t=1.0.csv"),
        "ChatGPT": ("results_ChatGPT4o_T=default_zero_shot.csv",
                    "results_ChatGPT4o_T=1,5.csv"),
        "Mistral": ("results_Mistral_large_t=default.csv",
                    "results_Mistral_large_t=1.5.csv"),
        "Gemini": ("results_Gemini_Flash_2.0_T=1.0.csv",
                   "results_Gemini_Flash_2.0_T=1.5.csv"),
    }
    stability = {}
    for mod, (fa, fb) in stability_pairs.items():
        if fa in scores and fb in scores:
            joined = pd.concat([scores[fa], scores[fb]], axis=1,
                               join="inner", keys=["a", "b"])
            stability[mod] = (joined["a"] == joined["b"]).mean() * 100

    if rows:
        write_report(rows, OUTPUT_DIR)
        write_thesis_tables(rows, OUTPUT_DIR, stability)
        print(f"\nDone. Summary written to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
