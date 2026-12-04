"""Case study of driving and car ASMR.

The general theme rule ``has_drive`` searches titles and descriptions and also matches phrases that are not about
driving (for example "hard drive", "drive-thru" role plays, or the common description warning "do not listen
while driving"). This module defines a stricter, title-only label for driving and car ASMR and reports:

* the size, growth and language mix of the subgenre,
* who makes it (channel concentration, specialist versus mixed channels),
* attention by duration band,
* pooled, same-sample pooled and within-channel estimates for the label, with the controls of the main models.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from asmr.analysis.supplementary.models import _design, _ols_cluster, n_groups_fe_count
from asmr.analysis.supplementary.shared import DURATION_ORDER, save_figure, save_table

DRIVE_WORDS = r"driv(?:e|es|ing|en)|drove|road\s*trips?|car\s+rides?|night\s*drives?|highway|motorway|freeway"
CAR_WORDS = r"cars?"
DRIVING_TITLE = re.compile(rf"\b(?:{DRIVE_WORDS}|{CAR_WORDS})\b", re.IGNORECASE)
DRIVE_ONLY = re.compile(rf"\b(?:{DRIVE_WORDS})\b", re.IGNORECASE)
# senses of "drive" and "car" that are not about driving or cars
EXCLUDE = re.compile(
    r"\b(?:hard|flash|usb|disk|google|thumb|external|sex|ssd|hdd|sd|pen|disc|optical)\s*-?\s*drives?\b"
    r"|\bdrive\s*-?\s*(?:thru|through|ins?)\b"
    r"|\bdriv(?:e|es|ing)\s+(?:you|me)\s+(?:crazy|insane|nuts|wild)\b",
    re.IGNORECASE,
)
OUTCOMES = (("log10_views_per_day", "log10 views per day"), ("log10_engagement_rate", "log10 engagement rate"))


def driving_label(titles: pd.Series) -> pd.DataFrame:
    """Return the title-only driving label and its subtype ("driving" or "car")."""
    t = titles.fillna("").astype(str)
    cleaned = t.str.replace(EXCLUDE, " ", regex=True)
    is_driving = cleaned.str.contains(DRIVING_TITLE)
    drive = cleaned.str.contains(DRIVE_ONLY)
    subtype = np.where(~is_driving, "", np.where(drive, "driving", "car"))
    return pd.DataFrame({"is_driving": is_driving, "driving_subtype": subtype}, index=titles.index)


def _channel_groups(d: pd.DataFrame) -> pd.Series:
    return d["channel_id"].fillna("unknown_" + d["video_id"])


def _overview(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    g = _channel_groups(df)
    per_channel = g.value_counts()
    driving_share_by_channel = df.groupby(g)["is_driving"].mean()
    for label, mask in (("driving and car", df["is_driving"]), ("driving subtype", df["driving_subtype"] == "driving"),
                        ("car subtype", df["driving_subtype"] == "car"), ("all other", ~df["is_driving"])):
        s = df[mask]
        ch = _channel_groups(s)
        vpd = s["views_per_day"]
        top10 = ch.value_counts().head(10).sum()
        views_by_ch = s.groupby(ch)["views_per_day"].sum().sort_values(ascending=False)
        rows.append({
            "group": label, "videos": len(s), "share_of_videos_pct": 100 * len(s) / len(df),
            "channels": ch.nunique(),
            "videos_per_channel_median": float(ch.value_counts().median()),
            "share_from_top10_channels_pct": 100 * top10 / max(len(s), 1),
            "share_views_per_day_top10_channels_pct": 100 * views_by_ch.head(10).sum() / max(views_by_ch.sum(), 1e-12),
            "median_views_per_day": float(vpd.median()), "mean_views_per_day": float(vpd.mean()),
            "median_duration_min": float(s["duration_minutes"].median()),
            "median_engagement_rate": float(s["engagement_rate"].median()),
            "pct_english": float(100 * (s["language"] == "English").mean()),
            "pct_from_single_video_channels": float(100 * ch.map(per_channel).eq(1).mean()),
            "pct_from_specialist_channels": float(100 * ch.map(driving_share_by_channel).ge(0.5).mean()),
            "median_channel_avg_views": float(s["channel_average_views"].median()),
        })
    return pd.DataFrame(rows)


def _by_year(df: pd.DataFrame) -> pd.DataFrame:
    y = df.groupby("upload_year").agg(videos=("video_id", "size"), driving=("is_driving", "sum"))
    y["share_pct"] = 100 * y["driving"] / y["videos"]
    d = df[df["is_driving"]]
    top3 = d.groupby("upload_year").apply(
        lambda s: 100 * _channel_groups(s).value_counts().head(3).sum() / len(s), include_groups=False)
    y["top3_channels_share_pct"] = top3.reindex(y.index)
    return y.reset_index()


def _by_duration(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for b in DURATION_ORDER:
        for label, mask in (("driving and car", df["is_driving"]), ("all other", ~df["is_driving"])):
            s = df[(df["duration_bucket"] == b) & mask]
            rows.append({"duration_bucket": b, "group": label, "videos": len(s),
                         "median_views_per_day": float(s["views_per_day"].median()) if len(s) else np.nan,
                         "mean_views_per_day": float(s["views_per_day"].mean()) if len(s) else np.nan})
    return pd.DataFrame(rows)


def _models(df: pd.DataFrame) -> pd.DataFrame:
    """Main-model specification with ``has_drive`` replaced by the title-only driving label."""
    work = df.copy()
    work["has_drive"] = work["is_driving"]
    d, terms, _ = _design(work)
    out = []
    for outcome, label in OUTCOMES:
        sub = d[d[outcome].replace([np.inf, -np.inf], np.nan).notna()]
        y = sub[outcome].to_numpy(float)
        groups = _channel_groups(sub).to_numpy()
        keep = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy() >= 2
        sw = sub[keep]
        gs = pd.Series(groups[keep], index=sw.index)
        mixed = sw.groupby(gs)["has_drive"].agg(lambda s: 0 < s.mean() < 1).sum()
        fits = [("pooled (year fixed effects)", *_ols_cluster(y, sub[terms].to_numpy(float), groups, terms), len(sub)),
                ("pooled, same sample as within channel",
                 *_ols_cluster(y[keep], sw[terms].to_numpy(float), groups[keep], terms), int(keep.sum()))]
        yw = sw[outcome] - sw[outcome].groupby(gs).transform("mean")
        Xw = sw[terms] - sw[terms].groupby(gs).transform("mean")
        varying = [t for t in terms if Xw[t].abs().sum() > 1e-9]
        fits.append(("within channel (channel + year fixed effects)",
                     *_ols_cluster(yw.to_numpy(float), Xw[varying].to_numpy(float), gs.to_numpy(), varying,
                                   intercept=False, dof_extra=n_groups_fe_count(gs)), int(keep.sum())))
        for model, coefs, r2, n_ch, n in fits:
            r = coefs.set_index("term").loc["has_drive"]
            out.append({"model": model, "outcome": label, "term": "driving and car (title)", "coef": r["coef"],
                        "se": r["se"], "p": r["p"], "pct_difference": (10 ** r["coef"] - 1) * 100,
                        "pct_ci_low": (10 ** r["ci_low"] - 1) * 100, "pct_ci_high": (10 ** r["ci_high"] - 1) * 100,
                        "n": n, "n_channels": n_ch, "r2": r2,
                        "channels_with_and_without_driving": int(mixed)})
    return pd.DataFrame(out)


def _figure(by_year: pd.DataFrame, models: pd.DataFrame) -> None:
    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.16,
                        specs=[[{"secondary_y": True}, {}]],
                        subplot_titles=("A. Driving and car ASMR uploads per year",
                                        "B. Difference in views per day"))
    by_year = by_year[by_year["upload_year"].notna()]
    fig.add_trace(go.Bar(x=by_year["upload_year"].astype(int), y=by_year["driving"], name="Videos",
                         marker_color="#4C72B0"), row=1, col=1)
    fig.add_trace(go.Scatter(x=by_year["upload_year"].astype(int), y=by_year["share_pct"], name="Share of uploads (%)",
                             mode="lines+markers", line=dict(color="#DD8452")), row=1, col=1, secondary_y=True)
    m = models[models["outcome"] == "log10 views per day"]
    labels = {"pooled (year fixed effects)": "Pooled", "pooled, same sample as within channel": "Pooled, same sample",
              "within channel (channel + year fixed effects)": "Within channel"}
    fig.add_trace(go.Scatter(
        x=m["pct_difference"], y=m["model"].map(labels), mode="markers", marker=dict(size=12, color="#222"),
        error_x=dict(type="data", symmetric=False, array=m["pct_ci_high"] - m["pct_difference"],
                     arrayminus=m["pct_difference"] - m["pct_ci_low"]), showlegend=False), row=1, col=2)
    fig.add_vline(x=0, line_dash="dot", line_color="grey", row=1, col=2)
    fig.update_layout(legend=dict(orientation="h", y=-0.15, x=0))
    fig.update_yaxes(title_text="Videos", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Share of uploads (%)", row=1, col=1, secondary_y=True, rangemode="tozero",
                     showgrid=False)
    fig.update_xaxes(title_text="Upload year", row=1, col=1)
    fig.update_xaxes(title_text="% difference (95% CI)", row=1, col=2)
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    save_figure(fig, "driving_case_study", width=1400, height=600)


def driving_case_study(df: pd.DataFrame) -> None:
    df = pd.concat([df, driving_label(df["title"])], axis=1)
    overview = _overview(df)
    by_year = _by_year(df)
    models = _models(df)
    save_table(overview, "driving_overview.csv")
    save_table(by_year, "driving_by_year.csv")
    save_table(_by_duration(df), "driving_by_duration.csv")
    save_table(models, "driving_models.csv")
    overlap = pd.crosstab(df["has_drive"].astype(bool), df["is_driving"]).reset_index()
    save_table(overlap.rename(columns={False: "title_label_false", True: "title_label_true"}),
               "driving_label_vs_theme_rule.csv")
    _figure(by_year, models)
