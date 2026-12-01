"""Markdown tables for REPORT.md, built from the result CSVs.

The public tables read ``results/public/`` (written by ``export_public.py``,
which removes SPI-derived results); the private ones read ``results/``.

Usage:
  python report_tables.py --source ../results/public --out ../results/public/TABLES.md
  python report_tables.py --source ../results --out <private dir>/TABLES.md --private
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

#: key prefix -> (country, donor survey, production stage)
KEY_INFO = {
    "acs_rent": ("US", "ACS 2022 (household heads)", "pre-subsidy rent"),
    "org_wages": ("US", "CPS ORG", "hourly wage"),
    "puf_chain_twin": ("US", "IRS PUF 2015 (uprated), tax units", "PUF tax-detail chain"),
    "puf_chain": ("US", "IRS PUF 2015 (uprated), tax units", "PUF tax-detail chain"),
    "puf_support": ("US", "CPS ASEC persons (reconstruction)", "PUF-support fills"),
    "scf": ("US", "SCF 2022", "wealth"),
    "sipp": ("US", "SIPP", "SIPP fills"),
    "voluntary_filing": ("US", "CPS ASEC", "voluntary filing"),
    "uk_lcfs_road_fuel": ("UK", "LCFS 2024-25", "road-fuel redraw"),
    "uk_lcfs": ("UK", "LCFS 2024-25", "consumption"),
    "uk_etb": ("UK", "ETB 1977-2024", "indirect taxes and services"),
    "uk_was_lisa": ("UK", "WAS round 8 (LISA holders)", "LISA balance"),
    "uk_was": ("UK", "WAS round 8", "wealth"),
    "uk_nts": ("UK", "NTS", "bus use band"),
    "uk_spi_stage1": ("UK", "SPI public use tape", "SPI income spine, stage 1"),
    "uk_property_finance": ("UK", "SPI public use tape", "property finance costs"),
    "uk_spi_stage2": ("UK", "FRS 2024-25 (release rebuild)", "SPI channel, stage 2"),
    "uk_spi_housing_shell": ("UK", "FRS 2024-25 (release rebuild)", "SPI housing shell"),
    "uk_uc_reporter_redraw": ("UK", "FRS 2024-25 (release rebuild)", "UC reporter redraw"),
    "uk_salary_sacrifice": ("UK", "FRS 2024-25 (release rebuild)", "salary sacrifice"),
}


def info(key: str) -> tuple[str, str, str]:
    for prefix in sorted(KEY_INFO, key=len, reverse=True):
        if key.startswith(prefix):
            return KEY_INFO[prefix]
    return ("?", "?", "?")


def pm(x, se, digits=2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    if se is None or (isinstance(se, float) and not np.isfinite(se)):
        return f"{x:+.{digits}f}"
    return f"{x:+.{digits}f} ± {se:.{digits}f}"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


def coverage_counts(cov: pd.DataFrame) -> str:
    t = cov.pivot_table(index="status", columns="country", values="output", aggfunc="count",
                        fill_value=0)
    t = t.reindex([s for s in ("measured", "measured_as", "derived", "binary_zero", "not_qrf",
                               "not_produced", "not_rebuilt", "pending", "unclassified")
                   if s in t.index])
    t.loc["total"] = t.sum()
    t = t.reset_index()
    return md(t)


def material_table(targets: pd.DataFrame) -> str:
    df = targets.copy()
    mp = df.get("material_production", pd.Series(False, index=df.index))
    mp = mp.fillna(False).astype(bool)
    df = df.loc[df["material"].fillna(False).astype(bool) | mp]
    rows = []
    for _, r in df.iterrows():
        country, survey, stage = info(r["key"])
        rows.append({
            "country": country, "donors": survey, "fit": r["key"], "target": r["target"],
            "folds": int(r["folds"]) if pd.notna(r.get("folds")) else "",
            "held-out contrast, % of total": pm(r["sel_pooled"], r["sel_pooled_se"]),
            "production recipients, % of drawn total": pm(r.get("prod_sel_pooled"),
                                                         r.get("prod_sel_pooled_se")),
            "_abs": abs(r["sel_pooled"]) if pd.notna(r["sel_pooled"]) else 0.0,
        })
    out = pd.DataFrame(rows).sort_values(["country", "fit", "_abs"],
                                         ascending=[False, True, False])
    return md(out.drop(columns="_abs"))


def all_measured(targets: pd.DataFrame) -> str:
    rows = []
    for _, r in targets.iterrows():
        rows.append({
            "fit": r["key"], "target": r["target"], "regime": r["regime"],
            "folds": int(r["folds"]) if pd.notna(r.get("folds")) else "",
            "held-out, %": pm(r["sel_pooled"], r["sel_pooled_se"]),
            "adaptive / honest − 1, %": pm(r.get("sel_vs_honest"), r.get("sel_vs_honest_se")),
            "production, %": pm(r.get("prod_sel_pooled"), r.get("prod_sel_pooled_se")),
            "material": ("held-out" if r.get("material") is True else "")
            + (" production" if r.get("material_production") is True else ""),
        })
    return md(pd.DataFrame(rows))


REMEDY_NAMES = ("honest fills", "min_samples_leaf=5", "min_samples_leaf=20",
                "weighted_leaves=True")


def remedies_table(compact: pd.DataFrame) -> str:
    rows = []
    for _, r in compact.iterrows():
        row = {"fit": r["key"], "target": r["target"],
               "contrast (leaf 1, adaptive, pooled)": pm(r["selection"], r["selection_se"])}
        for n in REMEDY_NAMES:
            row[f"{n}: effect on total"] = pm(r[f"{n}: effect"], r[f"{n}: effect_se"])
            row[f"{n}: residual contrast"] = (f"{r[f'{n}: residual']:+.2f}"
                                               if pd.notna(r[f"{n}: residual"]) else "—")
            row[f"{n}: pinball change"] = pm(r[f"{n}: pinball"], r[f"{n}: pinball_se"], 1)
        rows.append(row)
    return md(pd.DataFrame(rows))


#: What counts as a contrast removed: under the brief's 0.5%-of-total threshold.
HAZARD_ABOVE = 1
REMOVED_BELOW = 0.5


def report_groups(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """Each country, the PUF chain apart from the other US fits, and everything.

    The PUF chain gets its own rows because its forests split on the imputed
    value itself on held-out donors (REPORT.md, section 4).
    """
    country = df["key"].map(lambda k: info(k)[0])
    puf = df["key"].str.startswith("puf_chain")
    return [("US", country.eq("US")), ("US outside the PUF chain", country.eq("US") & ~puf),
            ("PUF chain", puf), ("UK", country.eq("UK")),
            ("All", pd.Series(True, index=df.index))]


def remedy_summary(compact: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Each remedy over the targets whose held-out contrast is material.

    One row per (group, remedy), the groups being each country and both
    together. Medians run over targets; "residual" is adaptive minus honest
    left under the remedy, in % of the held-out total. Pinball and coverage
    come from the positive forest's quantiles on held-out positive donors.
    """
    material = targets.loc[targets["material"].astype(str).str.lower().eq("true"),
                           ["key", "target"]]
    df = compact.merge(material, on=["key", "target"])
    rows = []
    for label, mask in report_groups(df):
        g = df.loc[mask]
        if g.empty:
            continue
        contrast = g["selection"].abs()
        for name in REMEDY_NAMES:
            residual = g[f"{name}: residual"].abs()
            pinball = g[f"{name}: pinball"].dropna()
            gap = g[f"{name}: vs_reported"].abs() - g["vs_reported"].abs()
            coverage = g[f"{name}: coverage_error"] - g["coverage_error"]
            rows.append({
                "group": label, "remedy": name, "targets": len(g),
                "median contrast (absolute)": contrast.median(),
                "median residual (absolute)": residual.median(),
                "targets with a smaller residual": int((residual < contrast).sum()),
                f"targets with residual below {REMOVED_BELOW}%":
                    int((residual < REMOVED_BELOW).sum()),
                "median pinball change, %": pinball.median() if len(pinball) else float("nan"),
                "targets with lower pinball": int((pinball < 0).sum()),
                f"targets with pinball up more than {HAZARD_ABOVE}%": int((pinball > HAZARD_ABOVE).sum()),
                "targets scored": len(pinball),
                "median change in coverage gap": coverage.median(),
                "median change in gap to reported total": gap.median(),
            })
    return pd.DataFrame(rows)


def remedy_hazards(compact: pd.DataFrame, targets: pd.DataFrame) -> str:
    """Targets on which a remedy raises pinball loss by more than ``HAZARD_ABOVE`` percent."""
    material = targets.loc[targets["material"].astype(str).str.lower().eq("true"),
                           ["key", "target"]]
    df = compact.merge(material, on=["key", "target"])
    rows = []
    for name in REMEDY_NAMES:
        hit = df.loc[pd.to_numeric(df[f"{name}: pinball"], errors="coerce") > HAZARD_ABOVE]
        for _, r in hit.sort_values(f"{name}: pinball", ascending=False).iterrows():
            rows.append({"remedy": name, "fit": r["key"], "target": r["target"],
                         "pinball change, %": pm(r[f"{name}: pinball"], r[f"{name}: pinball_se"], 1)})
    return md(pd.DataFrame(rows)) if rows else "None."


FULL_SIZE_NAMES = ("honest fills", "min_samples_leaf=5", "min_samples_leaf=20",
                   "weighted_leaves=True", "half-size adaptive")
LARGE_HAZARD = 100


def full_size_summary(full: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Each configuration against the fold's production-size forest.

    One row per (group, configuration), over the targets whose held-out
    contrast is material. The baseline is the leaf-1 pooled forest grown on
    every donor of the sign, which is production's construction at production's
    size. The production column needs every target of the group: the public
    files carry no UK production number, so a group holding UK targets shows
    none there.
    """
    material = targets.loc[targets["material"].astype(str).str.lower().eq("true"),
                           ["key", "target"]]
    df = full.merge(material, on=["key", "target"])
    if "prod_effect" not in df:
        df["prod_effect"] = float("nan")
    base = df.loc[df["config"].eq("production"), ["key", "target", "vs_reported", "coverage_error"]]
    base = base.rename(columns={"vs_reported": "base_vs_reported", "coverage_error": "base_coverage"})
    df = df.loc[df["config"].ne("production")].merge(base, on=["key", "target"])
    rows = []
    for label, mask in report_groups(df):
        for name in FULL_SIZE_NAMES:
            g = df.loc[mask & df["config"].eq(name)]
            if g.empty:
                continue
            pinball = pd.to_numeric(g["pinball_change"], errors="coerce").dropna()
            prod = pd.to_numeric(g["prod_effect"], errors="coerce")
            gap = g["vs_reported"].abs() - g["base_vs_reported"].abs()
            rows.append({
                "group": label, "configuration": name, "targets": len(g),
                "median effect on the total (absolute)": g["effect"].abs().median(),
                "median effect on production recipients (absolute)":
                    prod.abs().median() if prod.notna().all() else float("nan"),
                "median pinball change, %": pinball.median() if len(pinball) else float("nan"),
                "targets with lower pinball": int((pinball < 0).sum()),
                f"targets with pinball up more than {HAZARD_ABOVE}%": int((pinball > HAZARD_ABOVE).sum()),
                f"targets with pinball up {LARGE_HAZARD}% or more": int((pinball >= LARGE_HAZARD).sum()),
                "targets scored": len(pinball),
                "median change in coverage gap": (g["coverage_error"] - g["base_coverage"]).median(),
                "median change in gap to reported total": gap.median(),
            })
    return pd.DataFrame(rows)


def full_size_hazards(full: pd.DataFrame, targets: pd.DataFrame) -> str:
    """Targets a configuration worsens by more than ``HAZARD_ABOVE`` percent at full size."""
    material = targets.loc[targets["material"].astype(str).str.lower().eq("true"),
                           ["key", "target"]]
    df = full.merge(material, on=["key", "target"])
    rows = []
    for name in FULL_SIZE_NAMES[:-1]:
        g = df.loc[df["config"].eq(name)]
        hit = g.loc[pd.to_numeric(g["pinball_change"], errors="coerce") > HAZARD_ABOVE]
        for _, r in hit.sort_values("pinball_change", ascending=False).iterrows():
            rows.append({"configuration": name, "fit": r["key"], "target": r["target"],
                         "pinball change, %": pm(r["pinball_change"], r["pinball_change_se"], 1)})
    return md(pd.DataFrame(rows)) if rows else "None."


def remedy_summary_md(summary: pd.DataFrame) -> str:
    out = summary.copy()
    for c in out.columns:
        if out[c].dtype == float:
            digits = 3 if "coverage" in c else 2
            out[c] = out[c].map(lambda x: "—" if pd.isna(x) else f"{x:.{digits}f}")
    return md(out)


def remedies_short(compact: pd.DataFrame) -> str:
    """Effect on the total (%) and pinball change (%) per remedy, one line each."""
    rows = []
    for _, r in compact.iterrows():
        row = {"fit": r["key"], "target": r["target"],
               "contrast": pm(r["selection"], r["selection_se"])}
        for n, short in zip(REMEDY_NAMES, ("honest", "leaf 5", "leaf 20", "tree weights")):
            row[f"{short}: total / residual / pinball"] = (
                f"{r[f'{n}: effect']:+.1f} / {r[f'{n}: residual']:+.1f} / "
                f"{r[f'{n}: pinball']:+.1f}")
        rows.append(row)
    return md(pd.DataFrame(rows))


def closer_summary(targets: pd.DataFrame) -> pd.DataFrame:
    """Which total lands nearer the held-out donors' reported total, per group.

    Runs over targets with a measured, nonzero contrast. "Forest as fitted" is
    the fold's own full forest, read as production reads it; adaptive and honest
    are the two fills of the half-sample trees. Gaps are absolute, % of the
    held-out reported total. Each fill's gap is the absolute value of its
    fold-mean signed gap, so opposite fold errors cancel. Medians, since a few
    rare targets run to thousands of percent.
    """
    sel = pd.to_numeric(targets["sel_pooled"], errors="coerce")
    df = targets.loc[sel.notna() & sel.ne(0)].copy()
    material = df["material"].astype(str).str.lower().eq("true")
    rows = []
    for label, mask in [*report_groups(df), ("All, material targets only", material)]:
        g = df.loc[mask]
        if g.empty:
            continue
        own = pd.to_numeric(g["own_vs_reported"], errors="coerce").abs()
        adaptive = pd.to_numeric(g["adaptive_vs_reported"], errors="coerce").abs()
        honest = pd.to_numeric(g["honest_vs_reported"], errors="coerce").abs()
        rows.append({"targets": label, "n": len(g), "forest as fitted": own.median(),
                     "adaptive fill": adaptive.median(), "honest fill": honest.median(),
                     "honest nearer than adaptive": int((honest < adaptive).sum()),
                     "honest nearer than forest as fitted": int((honest < own).sum())})
    return pd.DataFrame(rows)


def closer_summary_md(summary: pd.DataFrame) -> str:
    out = summary.copy()
    for c in ("forest as fitted", "adaptive fill", "honest fill"):
        out[c] = out[c].map(lambda x: f"{x:.2f}")
    return md(out)


def production_vs_held_out(targets: pd.DataFrame) -> str:
    """The contrast on the production recipients beside the contrast on held-out donors.

    The PUF chain's rows use adaptive over honest minus one as well as the
    percent of the drawn total, which reads unreliably on that chain.
    """
    from scipy.stats import spearmanr

    def num(col: str) -> pd.Series:
        return pd.to_numeric(targets[col], errors="coerce") if col in targets else pd.Series(
            float("nan"), index=targets.index)

    held = num("sel_pooled")
    df = targets.loc[held.notna() & held.ne(0)].assign(
        held=held, prod=num("prod_sel_pooled"), ratio=num("prod_sel_vs_honest"))
    masks = dict(report_groups(df))
    rows = []
    for label, group, column in (("US", "US", "prod"),
                                 ("US outside the PUF chain", "US outside the PUF chain", "prod"),
                                 ("PUF chain, % of the drawn total", "PUF chain", "prod"),
                                 ("PUF chain, adaptive over honest minus one", "PUF chain", "ratio"),
                                 ("UK", "UK", "prod")):
        g = df.loc[masks[group] & df[column].notna()]
        if len(g) < 3:
            continue
        rows.append({"targets": label, "n": len(g),
                     "same sign": int((np.sign(g["held"]) == np.sign(g[column])).sum()),
                     "median absolute, held-out": f"{g['held'].abs().median():.2f}",
                     "median absolute, production": f"{g[column].abs().median():.2f}",
                     "Spearman rank correlation": f"{spearmanr(g['held'], g[column]).statistic:.2f}"})
    return md(pd.DataFrame(rows))


def scaling_summary(scaling: pd.DataFrame) -> str:
    """How the contrast moved when each fold's training donors halved again."""
    df = scaling.loc[pd.to_numeric(scaling["ratio"], errors="coerce").notna()]
    df = df.assign(ratio=pd.to_numeric(df["ratio"]))
    ratio = df["ratio"]
    finite = ratio[np.isfinite(ratio)]
    row = {"fits": df["key"].nunique(), "targets": len(df),
           "median ratio": f"{finite.median():.2f}",
           "lower quartile": f"{finite.quantile(.25):.2f}",
           "upper quartile": f"{finite.quantile(.75):.2f}",
           "targets with ratio above 1": int((finite > 1).sum())}
    return md(pd.DataFrame([row]))


def draw_summary_row(draws: pd.DataFrame) -> dict[str, int | float]:
    """The contrast in production's expected draws beside the contrast in pooled means."""
    df = draws.loc[pd.to_numeric(draws["sel_boot_mean"], errors="coerce").notna()]
    report, mean, draw = (pd.to_numeric(df[c]) for c in ("sel_mean", "sel_boot_mean", "sel_draw"))
    own, shift = pd.to_numeric(df["own_draw_gap"]), (draw - mean).abs()
    mass = pd.to_numeric(df["mass_effect"]).abs()
    return {"fits": df["key"].nunique(), "targets": len(df),
            "same sign": int((np.sign(mean) == np.sign(draw)).sum()),
            "median contrast in means": float(mean.abs().median()),
            "median contrast at survey-weight mass": float(report.abs().median()),
            "median contrast in draws": float(draw.abs().median()),
            "median shift": float(shift.median()),
            "largest shift": float(shift.max()),
            "median draw gap": float(own.median()),
            "smallest draw gap": float(own.min()),
            "largest draw gap": float(own.max()),
            "median mass effect": float(mass.median()),
            "largest mass effect": float(mass.max()),
            # The same draws against the survey-weight honest fill the rest of the
            # report uses: the shift then also carries the honest fill's resampling.
            "same sign as survey-weight means": int((np.sign(report) == np.sign(draw)).sum()),
            "median shift from survey-weight means": float((draw - report).abs().median()),
            "largest shift from survey-weight means": float((draw - report).abs().max()),
            "largest shift target": str(df.loc[(draw - report).abs().idxmax(), "key"]) + "/"
                                    + str(df.loc[(draw - report).abs().idxmax(), "target"])}


def draw_summary(draws: pd.DataFrame) -> str:
    return md(pd.DataFrame([{k: f"{v:.2f}" if isinstance(v, float) else v
                             for k, v in draw_summary_row(draws).items()}]))


def reproduction_table() -> str:
    """What each capture checked against production, from the capture records."""
    res = ROOT / "results"
    rows = []
    us = json.loads((res / "capture_us.json").read_text())
    for stage, rec in us.items():
        for c in rec.get("checks", []):
            rows.append({"fit": stage, "check": c["label"], "kind": "replay of released values",
                         "result": f"share exact {c['share_exact']:.4f}; weighted totals differ "
                                   f"by {100 * c['weighted_total_rel_diff']:.4f}%",
                         "rows": c["n"]})
    acs = json.loads((res / "capture_us_acs_rent.json").read_text())["check"]["rent"]
    rows.append({"fit": "acs_rent", "check": "rent (household heads)",
                 "kind": "redraw on rebuilt recipients",
                 "result": f"share exact {acs['share_exact']:.2f}; reconstructed total "
                           f"{100 * (acs['reconstructed_total'] / acs['production_total'] - 1):+.1f}% "
                           "vs released", "rows": ""})
    sup = json.loads((res / "capture_us_puf_support.json").read_text())
    for stage, rec in sup.items():
        for c in rec.get("checks", []):
            for t, v in c.items():
                if not v.get("production_total"):
                    continue
                rows.append({"fit": f"puf_support_{stage}", "check": t,
                             "kind": "reconstruction (different training pool)",
                             "result": "reconstructed total "
                                       f"{100 * (v['reconstructed_total'] / v['production_total'] - 1):+.0f}% "
                                       "vs released", "rows": ""})
    twin = json.loads((res / "capture_us_puf_chain_twin.json").read_text())
    rows.append({"fit": "puf_chain_twin", "check": "production recipients with an ASEC twin",
                 "kind": "recipient coverage",
                 "result": f"{twin['with_asec_twin']:,} of {twin['puf_units']:,} PUF units "
                           f"({100 * twin['weight_share']:.0f}% of their weight)", "rows": ""})
    return md(pd.DataFrame(rows))


def uk_rebuild_checks() -> str:
    """The UK release rebuilds' checks against the build's receipts and draws.

    Private: the recipient side counts SPI-channel rows.
    """
    rec = json.loads((ROOT / "results/capture_uk_release.json").read_text())
    rows = []
    ss = rec["uk_salary_sacrifice"]["check"]
    rows.append({"fit": "uk_salary_sacrifice", "check": "training rows; prediction rows; "
                 "post-conversion headcount; recipient rows reproduced",
                 "receipt": f"{ss['receipt']['training_rows']:,}; "
                            f"{ss['receipt']['prediction_rows']:,}; "
                            f"{ss['receipt']['post_headcount']:,.0f}",
                 "rebuild": f"{ss['rebuild']['training_rows']:,}; "
                            f"{ss['rebuild']['prediction_rows']:,}; "
                            f"{ss['rebuild']['post_headcount']:,.0f}; "
                            f"{100 * ss['recipients']['rows_reproduced']:.1f}%"})
    hs = rec["uk_spi_housing_shell"]["check"]
    share = hs["redraw_equals_release_share"]
    rows.append({"fit": "uk_spi_housing_shell", "check": "training and recipient households; "
                 "redraw equal to the release",
                 "receipt": f"{hs['receipt_training_households']:,}; "
                            f"{hs['receipt_recipient_households']:,}",
                 "rebuild": f"{hs['training_households']:,}; {hs['recipient_households']:,}; "
                            f"{100 * min(share.values()):.1f}-{100 * max(share.values()):.1f}% "
                            "of recipients per column"})
    s2 = rec["uk_spi_stage2"]["check"]
    share = {k: v for k, v in s2["redraw_equals_release_share"].items() if v is not None}
    low = sorted(share.items(), key=lambda kv: kv[1])[:3]
    rows.append({"fit": "uk_spi_stage2", "check": "recipient rows; positive training and "
                 "recipient rows; redraw equal to the release",
                 "receipt": f"{s2['receipt']['recipient_rows']:,}; "
                            f"{s2['receipt']['training_positive_receipt_rows']:,}; "
                            f"{s2['receipt']['recipient_positive_receipt_rows']:,}",
                 "rebuild": f"{s2['rebuild']['recipient_rows']:,}; "
                            f"{s2['rebuild']['training_positive_receipt_rows']:,}; "
                            f"{s2['rebuild']['recipient_positive_receipt_rows']:,}; lowest: "
                            + ", ".join(f"{k} {100 * v:.0f}%" for k, v in low)})
    uc = rec["uk_uc_reporter_redraw"]["check"]
    rows.append({"fit": "uk_uc_reporter_redraw", "check": "training benefit units; screened "
                 "SPI benefit units; SPI persons whose UC equals the release's",
                 "receipt": f"{uc['receipt']['training_benunits']:,}; "
                            f"{uc['receipt']['screened_spi_benunits']:,}",
                 "rebuild": f"{uc['rebuild']['training_benunits']:,}; "
                            f"{uc['rebuild']['screened_spi_benunits']:,}; "
                            f"{100 * uc['spi_person_uc_equals_release_share']:.1f}%"})
    return md(pd.DataFrame(rows))


def smoothing_check_md(check: pd.DataFrame) -> str:
    """The synthetic split for every process, donor count, growth target and averaging."""
    rows = []
    for _, r in check.iterrows():
        rows.append({"process": r["process"], "donors": int(r["donors"]),
                     "trees grown on": r["trees grown on"], "averaging": r["mode"],
                     "seeds": int(r["seeds"]),
                     "contrast": pm(r["contrast"], r["contrast_se"]),
                     "selection": pm(r["selection"], r["selection_se"]),
                     "smoothing": pm(r["smoothing"], r["smoothing_se"]),
                     "smoothing from the fitted mean": pm(r["smoothing_estimated"],
                                                          r["smoothing_estimated_se"]),
                     "estimate's error": pm(r["estimate_error"], r["estimate_error_se"])})
    return md(pd.DataFrame(rows))


def _estimated(smoothing: pd.DataFrame) -> pd.Series:
    return smoothing["estimated"].astype(str).str.lower().eq("true")


def smoothing_md(smoothing: pd.DataFrame) -> str:
    """Each target's contrast split with a conditional mean fitted on held-out donors."""
    df = smoothing.loc[_estimated(smoothing)
                       & pd.to_numeric(smoothing.get("contrast"), errors="coerce").notna()]
    rows = []
    for _, r in df.iterrows():
        prod = pd.to_numeric(pd.Series([r.get("prod_contrast")]), errors="coerce").iloc[0]
        rows.append({"fit": r["key"], "target": r["target"],
                     "contrast": pm(r["contrast"], r["contrast_se"]),
                     "estimated smoothing": pm(r["smoothing"], r["smoothing_se"]),
                     "estimated selection": pm(r["selection_est"], r["selection_est_se"]),
                     "per-tree contrast": pm(r["contrast_tree"], r["contrast_tree_se"]),
                     "per-tree estimated smoothing": pm(r["smoothing_tree"], r["smoothing_tree_se"]),
                     "production: contrast / estimated smoothing, % of drawn": (
                         f"{pm(r.get('prod_contrast'), r.get('prod_contrast_se'))} / "
                         f"{pm(r.get('prod_smoothing'), r.get('prod_smoothing_se'))}"
                         if pd.notna(prod) else "—"),
                     "estimated selection material": "yes" if str(
                         r.get("material_selection_est")).lower() == "true" else ""})
    return md(pd.DataFrame(rows))


LCFS_BUILD_RECORD = (ROOT / "prereqs/uk_staged_a6299504/staged/"
                     "uk-frs-calibration-attempt-20261025T091414Z-a6299504/build_record.json")


def lcfs_levelling(targets: pd.DataFrame, build_record: Path = LCFS_BUILD_RECORD) -> str:
    """The build's division over-draw ratios beside each division's contrast.

    Private: the ratios are weighted frame spend, and the frame holds the
    SPI-channel households.
    """
    from scipy.stats import spearmanr

    rec = json.loads(build_record.read_text())
    lev = (rec["spine_provenance"]["stage_evidence"]["lcfs_consumption"]["recomposed_totals"]
           ["division_levelling"])
    lcfs = targets.loc[targets["key"].eq("uk_lcfs")].set_index("target")
    rows = []
    for division, v in lev["divisions"].items():
        r = lcfs.loc[division]
        rows.append({"division": division.removesuffix("_consumption"),
                     "contrast, % (held-out)": r["sel_pooled"],
                     "se": r["sel_pooled_se"], "over-draw ratio": v["ratio"],
                     "levelling factor": v["factor"]})
    df = pd.DataFrame(rows).sort_values("contrast, % (held-out)", ascending=False)
    rho = spearmanr(df["contrast, % (held-out)"], df["over-draw ratio"])
    out = df.assign(**{
        "contrast, % (held-out)": [pm(a, b) for a, b in zip(df["contrast, % (held-out)"],
                                                            df["se"])],
        "over-draw ratio": df["over-draw ratio"].map(lambda x: f"{x:.3f}"),
        "levelling factor": df["levelling factor"].map(
            lambda x: "—" if x == 1.0 else f"{x:.3f}")}).drop(columns="se")
    return (md(out) + f"\n\nShared ratio {lev['shared_ratio']:.4f} (rule "
            f"`{lev['rule']}`, basis `{lev['basis']}`). Spearman rank correlation of "
            f"the contrast with the over-draw ratio over the {len(df)} divisions: "
            f"{rho.statistic:.3f} (p = {rho.pvalue:.4f}).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=ROOT / "results/public")
    ap.add_argument("--out", type=Path, default=ROOT / "results/public/TABLES.md")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()
    if args.out.resolve().is_relative_to(ROOT):
        if args.private:
            ap.error("--private requires an --out path outside the repository")
        if args.source.resolve() != ROOT / "results/public":
            ap.error("repository output requires --source results/public")
    targets = pd.read_csv(args.source / "all_targets.csv")
    for col in ("material", "material_production"):
        if col in targets:
            targets[col] = targets[col].map({True: True, False: False, "True": True,
                                             "False": False}).astype(object)
    cov = pd.read_csv(args.source / "coverage.csv")
    parts = ["# Tables\n", "Generated by `harness/report_tables.py` from "
             f"`{args.source.relative_to(ROOT) if args.source.is_relative_to(ROOT) else args.source}`."
             " The contrast is adaptive minus honest fills of the same trees, as % of the "
             "held-out fold's reported total (held-out) or of the production recipients' "
             "drawn total (production); mean over 5 folds ± its standard error. It carries "
             "selection (the splits' use of the filling rows' values) and the two fills' "
             "different smoothing; the smoothing sections split it.\n",
             "## Coverage of production QRF outputs\n", coverage_counts(cov), "",
             "## Material targets\n", "The contrast exceeds its fold standard error and 0.5% of "
             "the total on the held-out donors or on the production recipients.\n",
             material_table(targets), ""]
    comp = args.source / "remedies_compact.csv"
    if comp.exists():
        c = pd.read_csv(comp)
        parts += ["## Remedies\n", "Each cell: effect on the total / residual contrast / "
                  "change in mean pinball loss, all %; effect and residual as % of the held-out "
                  "reported total, pinball relative to production's configuration.\n",
                  remedies_short(c), ""]
        material_col = targets[["key", "target", "material"]]
        parts += ["## Remedies across fits\n", "Over the targets whose held-out contrast is "
                  "material. Contrast and residual are % of the held-out total. A coverage gap "
                  "is the mean absolute difference between each tau and the share of held-out "
                  "positive donors at or below that quantile; a gap to the reported total is the "
                  "absolute difference between the imputed and the held-out reported total, %. "
                  "Negative changes improve on production's configuration.\n",
                  remedy_summary_md(remedy_summary(c, material_col)), ""]
        parts += [f"## Where a remedy raises pinball loss by more than {HAZARD_ABOVE}%\n",
                  "Over the same targets, the change from production's configuration, mean over "
                  "folds ± its standard error.\n", remedy_hazards(c, material_col), ""]
    full = args.source / "full_size.csv"
    if full.exists():
        f = pd.read_csv(full)
        material_col = targets[["key", "target", "material"]]
        parts += ["## Remedies at production's forest size\n", "Over the targets whose held-out "
                  "contrast is material. The baseline is the fold's leaf-1 pooled forest grown on "
                  "every donor of the sign. Honest fills and the half-size adaptive fill come from "
                  "the same-tree test's half-size trees; the leaf floors and tree weights grow at "
                  "full size. The effect on the total is % of the held-out reported total. The "
                  "effect on production recipients is the configuration's total over the baseline's "
                  "on those recipients, minus one, %. Negative changes improve on the baseline.\n",
                  remedy_summary_md(full_size_summary(f, material_col)), ""]
        parts += [f"## Where a configuration raises pinball loss by more than {HAZARD_ABOVE}% at "
                  "production's forest size\n", "Over the same targets, the change from the fold's "
                  "full-size forest, mean over folds ± its standard error.\n",
                  full_size_hazards(f, material_col), ""]
    parts += ["## Which total lands nearer the held-out reported total\n",
              "Median absolute gap to the held-out donors' reported total, % of that total, over "
              "targets with a measured, nonzero contrast. Each gap is the absolute value of the "
              "fold-mean signed gap, so opposite fold errors cancel. The forest as fitted is the "
              "fold's full forest, read as production reads it; the two fills belong to the "
              "half-sample trees. Targets share donors within a fit, so these counts describe the targets "
              "rather than independent trials.\n", closer_summary_md(closer_summary(targets)), ""]
    if pd.to_numeric(targets["prod_sel_pooled"], errors="coerce").notna().any():
        parts += ["## Production recipients beside held-out donors\n",
                  "The contrast as % of the drawn total on production recipients (or, on the PUF "
                  "chain's second row, adaptive over honest minus one) and of the reported total "
                  "on held-out donors.\n", production_vs_held_out(targets), ""]
    scaling = args.source / "scaling.csv"
    if scaling.exists():
        parts += ["## The contrast as training donors halve\n",
                  "Ratio of the contrast after thinning each fold's training donors to half, over "
                  "the contrast as run, held-out donors.\n",
                  scaling_summary(pd.read_csv(scaling)), ""]
    draws = args.source / "draw_means.csv"
    if draws.exists():
        parts += ["## The contrast in production's expected draws\n",
                  "Held-out donors, % of the held-out reported total. The honest fill here takes "
                  "integer masses built as production builds in-bag ones. The contrast in means "
                  "compares each fill's pooled mean; the contrast in draws compares each fill's "
                  "expected draw on Microcosm's quantile grid. The shift is the absolute difference "
                  "between them; the draw gap is the fold's full forest's expected draw over its "
                  "pooled mean, minus one; the mass effect is the absolute change in the contrast in "
                  "means from giving the honest fill integer masses instead of survey-weight "
                  "masses.\n", draw_summary(pd.read_csv(draws)), ""]
    check = args.source / "smoothing_check.csv"
    if check.exists():
        parts += ["## Synthetic processes: the contrast split\n",
                  "`harness/smoothing_check.py`: % of the recipients' true total, mean over seeds "
                  "± its standard error. Selection and smoothing use the known conditional mean; "
                  "the fitted mean is `selection.mean_model` fitted on a held-out sample, as the "
                  "real-data split fits it, and its error is its smoothing minus the true "
                  "smoothing.\n", smoothing_check_md(pd.read_csv(check)), ""]
    smoothing = args.source / "smoothing.csv"
    if smoothing.exists():
        s = pd.read_csv(smoothing)
        n_missing = int((~_estimated(s)).sum())
        parts += ["## The contrast split into selection and smoothing\n",
                  "`harness/smoothing.py`: held-out donors, % of the held-out reported total, "
                  "mean over 5 folds ± its standard error. Estimated smoothing evaluates a "
                  "conditional mean fitted on each sign's held-out donors (which fill no tree) at "
                  "the filling rows; estimated selection is the contrast minus it. Estimated "
                  "selection is material when it exceeds its fold standard error and 0.5%. "
                  f"{n_missing} targets lack an estimate, because some fold left fewer than "
                  "100 held-out donors of a sign or the target rests on too few donors to "
                  "report.\n", smoothing_md(s), ""]
    parts += ["## Reproduction checks (US)\n", reproduction_table(), ""]
    if args.private:
        parts += ["## UK release rebuilds against the build\n", uk_rebuild_checks(), ""]
        parts += ["## LCFS division levelling against the contrast\n",
                  lcfs_levelling(pd.read_csv(args.source / "all_targets.csv")), ""]
    parts += ["## Every measured target\n", all_measured(targets), ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(parts))
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
