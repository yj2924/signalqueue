"""Evidence cards and the action queue (the product output a PM reads).

One evidence card per top-ranked theme: what the theme is (top c-TF-IDF terms), how big and
how fast it is growing, how severe, how companies answered, which companies and CFPB issues
it covers, and representative narratives (the complaints closest to the theme centroid
inside the lookback window, at most one per company so one firm cannot fill the card).

Outputs: reports/evidence_cards.json, reports/action_queue.md, and two figures.

    uv run python -m signalqueue.cards --top 15
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from signalqueue.config import load_config  # noqa: E402
from signalqueue.priority import SEVERITY_COLUMNS, window_bounds  # noqa: E402
from signalqueue.topics import read_assignments  # noqa: E402

COMPONENTS = ["volume", "growth", "severity", "response"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
TEXT = "#191919"
MUTED = "#666666"


def theme_names(topics_report: dict) -> dict[str, dict]:
    """Theme id -> {name, terms} from reports/topics.json."""
    out = {}
    for group in topics_report["groups"].values():
        for tid, t in group["topics"].items():
            out[tid] = {"name": t.get("name", ", ".join(t["terms"][:3])), "terms": t["terms"]}
    return out


def representative(
    evidence: pd.DataFrame, theme: str, start, end, k: int = 3, max_chars: int = 600
) -> list[dict]:
    """Up to k narratives closest to the centroid, one per company, inside the window."""
    ev = evidence[
        (evidence["theme"].astype(str) == theme)
        & (evidence["date_received"] >= start)
        & (evidence["date_received"] <= end)
    ]
    ev = ev.sort_values("similarity", ascending=False).drop_duplicates("company").head(k)
    out = []
    for _, r in ev.iterrows():
        text = " ".join(str(r["narrative"]).split())
        out.append(
            {
                "complaint_id": int(r["complaint_id"]),
                "date_received": str(pd.Timestamp(r["date_received"]).date()),
                "company": str(r["company"]),
                "issue": str(r["issue"]),
                "similarity": round(float(r["similarity"]), 3),
                "narrative": text
                if len(text) <= max_chars
                else text[:max_chars].rsplit(" ", 1)[0] + " ...",
            }
        )
    return out


def build_cards(
    scored: pd.DataFrame,
    assignments: pd.DataFrame,
    evidence: pd.DataFrame,
    weekly: pd.DataFrame,
    names: dict,
    as_of: pd.Timestamp,
    cfg: dict,
    top: int,
) -> list[dict]:
    start, end = window_bounds(as_of, cfg["priority"]["lookback_weeks"])
    win = assignments[
        (assignments["date_received"] >= start) & (assignments["date_received"] <= end)
    ]
    win = win.assign(theme=win["theme"].astype(str))
    cards = []
    for theme, row in scored[scored["eligible"]].head(top).iterrows():
        sub = win[win["theme"] == theme]
        companies = sub["company"].astype(str).value_counts()
        issues = sub["issue"].astype(str).value_counts(normalize=True).head(3)
        sub_issues = sub["sub_issue"].astype(str).value_counts(normalize=True).head(3)
        series = weekly.loc[theme, [w for w in weekly.columns if w <= as_of]].tail(24)
        cards.append(
            {
                "rank": int(row["rank"]),
                "theme": theme,
                "name": names.get(theme, {}).get("name", theme),
                "terms": names.get(theme, {}).get("terms", []),
                "product_group": row["product_group"],
                "action": row["action"],
                "owner": row["owner"],
                "priority": round(float(row["priority"]), 1),
                "points": {k: round(float(row[f"points_{k}"]), 1) for k in COMPONENTS},
                "window": [str(start.date()), str(end.date())],
                "complaints_in_window": int(row["n"]),
                "growth_z_last4w": round(float(row["growth_z"]), 2),
                "growth_pct_last4w_vs_prev": None
                if pd.isna(row["growth_pct_last4_vs_prev"])
                else round(float(row["growth_pct_last4_vs_prev"]), 3),
                "severity_share": round(float(row["severity_share"]), 3),
                "severity_breakdown": {
                    c: round(float(row[f"share_{c}"]), 3) for c in SEVERITY_COLUMNS
                },
                "untimely_share": round(float(row["untimely_share"]), 4),
                "no_relief_share": round(float(row["no_relief_share"]), 3),
                "n_companies": int(row["n_companies"]),
                "top_companies": {c: round(n / len(sub), 3) for c, n in companies.head(3).items()},
                "concentrated_in_one_company": bool(row["concentrated"]),
                "template_share": round(float(row.get("template_share", 0.0)), 3),
                "templated": bool(row.get("templated", False)),
                "top_issues": issues.round(3).to_dict(),
                "top_sub_issues": sub_issues.round(3).to_dict(),
                "weekly_counts_last_24w": {str(w.date()): int(v) for w, v in series.items()},
                "evidence": representative(evidence, theme, start, end),
            }
        )
    return cards


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def to_markdown(cards: list[dict], summary: dict) -> str:
    """Action queue as Markdown: ranked list, then one card per theme."""
    lines = [
        "# SignalQueue action queue",
        "",
        f"Window: {summary['window'][0]} to {summary['window'][1]}. "
        f"{summary['themes_ranked']} themes had at least the minimum number of complaints "
        "and were ranked. Score = 100 x weighted percentile ranks of volume, growth, "
        "severity and response gap (see docs/PRD.md).",
        "",
        "## Queue",
        "",
    ]
    for c in cards:
        flag = " [one company > 60% of complaints]" if c["concentrated_in_one_company"] else ""
        if c["templated"]:
            flag += " [mostly repeated template text]"
        lines.append(
            f"{c['rank']}. **{c['name']}** ({c['product_group']}, `{c['theme']}`): "
            f"score {c['priority']}, {c['action']}, owner: {c['owner']}. "
            f"{c['complaints_in_window']:,} complaints, severity {_pct(c['severity_share'])}, "
            f"growth z {c['growth_z_last4w']}{flag}"
        )
    lines += ["", "## Evidence cards", ""]
    for c in cards:
        sev = ", ".join(
            f"{k.replace('_', ' ')} {_pct(v)}" for k, v in c["severity_breakdown"].items() if v > 0
        )
        comps = ", ".join(f"{k} ({_pct(v)})" for k, v in c["top_companies"].items())
        issues = "; ".join(f"{k} ({_pct(v)})" for k, v in c["top_issues"].items())
        growth = (
            "n/a"
            if c["growth_pct_last4w_vs_prev"] is None
            else f"{100 * c['growth_pct_last4w_vs_prev']:+.0f}%"
        )
        lines += [
            f"### {c['rank']}. {c['name']}",
            "",
            f"1. Theme: `{c['theme']}`; top terms: {', '.join(c['terms'])}.",
            f"2. Action: {c['action']}; owner: {c['owner']}; score {c['priority']} "
            f"(volume {c['points']['volume']}, growth {c['points']['growth']}, "
            f"severity {c['points']['severity']}, response {c['points']['response']}).",
            f"3. Size and trend: {c['complaints_in_window']:,} complaints in the window; "
            f"last 4 weeks vs earlier weeks {growth}; max robust z in last 4 weeks "
            f"{c['growth_z_last4w']}.",
            f"4. Severity: {_pct(c['severity_share'])} of narratives ({sev or 'none'}).",
            f"5. Company response: {_pct(c['no_relief_share'])} closed without relief, "
            f"{_pct(c['untimely_share'])} answered late.",
            f"6. Companies: {c['n_companies']} companies; top: {comps}"
            + (
                " (concentrated: likely one firm's problem)."
                if c["concentrated_in_one_company"]
                else "."
            ),
            f"7. CFPB issues: {issues}.",
            f"8. Repeated text: {_pct(c['template_share'])} of narratives repeat word for word "
            "3+ times in the window"
            + (" (templated: volume overstates independent voices)." if c["templated"] else "."),
            "",
            "Representative narratives (CFPB-redacted, closest to the theme centre):",
            "",
        ]
        for i, e in enumerate(c["evidence"], 1):
            lines.append(
                f"{i}. Complaint {e['complaint_id']}, {e['date_received']}, "
                f'{e["company"]}: "{e["narrative"]}"'
            )
        lines.append("")
    return "\n".join(lines)


def plot_queue(cards: list[dict], path: Path) -> None:
    """Stacked horizontal bars: priority points by component for the queued themes."""
    cards = cards[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(cards) + 1.4))
    left = [0.0] * len(cards)
    labels = [f"{c['rank']}. {c['name'][:38]} ({c['product_group']})" for c in cards]
    for comp, color in zip(COMPONENTS, COLORS, strict=True):
        vals = [c["points"][comp] for c in cards]
        ax.barh(
            labels,
            vals,
            left=left,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            height=0.62,
            label=comp,
        )
        left = [a + b for a, b in zip(left, vals, strict=True)]
    for y, total in enumerate(left):
        ax.text(total + 0.8, y, f"{total:.0f}", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, 105)
    ax.set_xlabel("priority score (0-100) = sum of weighted percentile points", color=MUTED)
    ax.set_title("Action queue: priority points by component", loc="left", color=TEXT)
    ax.legend(loc="lower right", frameon=False, fontsize=8, title="component", title_fontsize=8)
    ax.tick_params(axis="y", labelsize=8, colors=TEXT)
    ax.tick_params(axis="x", colors=MUTED)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_theme_weeks(
    weekly: pd.DataFrame, spikes: pd.DataFrame, theme: str, name: str, path: Path
) -> None:
    """Weekly complaints of one theme with detected spike weeks marked."""
    s = weekly.loc[theme]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(s.index, s.values, color=COLORS[0], linewidth=2)
    sp = spikes[spikes["theme"] == theme]
    if len(sp):
        ax.scatter(
            pd.to_datetime(sp["week"]),
            sp["count"],
            s=40,
            color=COLORS[1],
            zorder=3,
            edgecolor="white",
            linewidth=1.5,
            label="spike (robust z >= 3.5)",
        )
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"Weekly complaints: {name} ({theme})", loc="left", fontsize=10, color=TEXT)
    ax.set_ylabel("complaints per week", color=MUTED)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Evidence cards and action queue")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args(argv)
    processed = Path(cfg["data"]["processed_path"]).parent
    reports = Path(cfg["paths"]["reports"])
    figures = Path(cfg["paths"]["figures"])
    figures.mkdir(parents=True, exist_ok=True)

    as_of = pd.Timestamp(json.loads((reports / "spikes.json").read_text())["as_of_week"])
    summary = json.loads((reports / "priority_summary.json").read_text())
    names = theme_names(json.loads((reports / "topics.json").read_text()))
    scored = pd.read_csv(reports / "priority_scores.csv", index_col="theme")
    weekly = pd.read_parquet(processed / "theme_weekly.parquet")
    weekly.columns = pd.to_datetime(weekly.columns)
    start, end = window_bounds(as_of, cfg["priority"]["lookback_weeks"])
    assignments = read_assignments(processed / "theme_assignments", start=start, end=end)
    evidence = pd.read_parquet(processed / "theme_evidence.parquet")
    evidence["date_received"] = pd.to_datetime(evidence["date_received"])
    spikes = pd.read_csv(reports / "spikes.csv")

    cards = build_cards(scored, assignments, evidence, weekly, names, as_of, cfg, args.top)
    (reports / "evidence_cards.json").write_text(json.dumps(cards, indent=2))
    (reports / "action_queue.md").write_text(to_markdown(cards, summary))
    plot_queue(cards, figures / "action_queue_scores.png")
    if cards:
        plot_theme_weeks(
            weekly, spikes, cards[0]["theme"], cards[0]["name"], figures / "top_theme_weekly.png"
        )
    print(f"wrote {len(cards)} evidence cards and reports/action_queue.md")


if __name__ == "__main__":
    main()
