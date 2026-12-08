import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.charts import INDIGO, LABELS, TEAL, name, show
from dashboard.components.layout import heading, table, warn_timing
from dashboard.data_loader import SUITES, TRIAL_KEY
from dashboard.metrics import completeness


def render(reports):
    audit_md = reports.markdown("EXECUTION_INTEGRITY.md")
    windows, original, replacement, replacement_windows, rerun = reports.audit()
    heading("Experimental Integrity", "Trial coverage, correction provenance, and open timing uncertainty.")
    corrected = windows.loc[windows.disposition.eq("replaced")]
    uncertain = windows.loc[windows.disposition.eq("retained_overlap_uncertain")]

    if len(uncertain):
        st.warning(f"{len(uncertain)} retained local_direct trials have uncertain measured sleep overlap.")
    else:
        st.success(f"All {len(corrected)} audit-flagged windows now use measured replacements. The originals remain archived.")
    st.subheader("Benchmark completeness", anchor=False)
    summaries = {label: reports.summary(path) for label, path in SUITES.items()}
    grid = pd.concat([
        completeness(summaries[label], reports.trials(path)).assign(Suite=label)
        for label, path in SUITES.items()
    ], ignore_index=True)
    table(grid[["Suite", *[c for c in grid if c != "Suite"]]])
    st.caption("Expected counts use each run's environment × policy × worker × repeat design, with its configured sample size.")

    st.subheader("Sleep and wake timeline", anchor=False)
    parts = dict(re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", audit_md, flags=re.MULTILINE | re.DOTALL))
    if timeline := parts.get("Sleep and wake timeline"):
        st.markdown(timeline.strip())
    else:
        st.info("Open the audit text below for the recorded timeline.")

    st.subheader("Original and replacement timings", anchor=False)
    metrics = ["p50_ms", "p95_ms", "p99_ms", "rps", "wall_s"]
    metric = st.selectbox("Audit comparison metric", metrics, index=2, format_func=LABELS.get)
    env = st.selectbox("Corrected environment", ["All", *corrected.environment.unique()])
    paired = original.merge(replacement, on=TRIAL_KEY, suffixes=("_original", "_replacement"), validate="one_to_one")
    if env != "All":
        paired = paired.loc[paired.environment.eq(env)]
    y = [f"{r.environment} · {name(r.profile)} · {r.workers}w / r{r.repeat}" for r in paired.itertuples()]
    fig = go.Figure()
    for version, color in (("original", INDIGO), ("replacement", TEAL)):
        fig.add_bar(x=paired[f"{metric}_{version}"], y=y, orientation="h", name=version.capitalize(),
                    marker_color=color, hovertemplate="%{y}<br>%{x:,.3f}<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group", yaxis=dict(autorange="reversed"), xaxis_title=LABELS[metric])
    show(fig, "integrity-original-replacement", height=max(290, len(paired)*32+120))
    st.caption("Policy identity is held constant. Colour distinguishes measurement versions in this comparison.")
    table(paired[[*TRIAL_KEY, f"{metric}_original", f"{metric}_replacement"]]
          .assign(profile=lambda f: f.profile.map(name)).round(3),
          {f"{metric}_original": f"Original {LABELS[metric]}",
           f"{metric}_replacement": f"Replacement {LABELS[metric]}", **LABELS})

    if len(uncertain):
        with st.expander("Uncertain trial windows"):
            warn_timing(uncertain, windows)
            table(uncertain[[*TRIAL_KEY, "policy_check_start_ict", "next_policy_check_or_file_end_ict",
                             "original_wall_s"]].assign(profile=lambda f: f.profile.map(name)), {
                **LABELS, "policy_check_start_ict": "Policy check start (ICT)",
                "next_policy_check_or_file_end_ict": "Next check or file write (ICT)",
                "original_wall_s": "Original measured duration (s)",
            })
            st.caption("Policy checks and file writes bound the trial. The audit could not establish the exact timing of measurement for these rows.")

    st.subheader("Validation gates and provenance", anchor=False)
    full_name = st.selectbox("Full suite", ["Full Docker", "Full Cloud Sensitivity"])
    summary = summaries[full_name]
    table(pd.DataFrame([
        {"Environment": row["environment"], "Status": row["status"], "Image ID": row["image_id"],
         "Storage image ID": row.get("storage_image_id", "Direct"),
         "Recorded gates": ", ".join(row["gates"])}
        for row in summary["scenarios"]
    ]))
    with st.expander("Workload, runtime and replacement metadata"):
        st.json({k: summary[k] for k in (
            "git_commit", "host", "docker_version", "compose_version", "snapshot_id",
            "checkpoint_sha256", "workload_sha256",
        )})
        st.json({k: rerun[k] for k in (
            "requests", "max_score_delta", "first_warmup", "final_trial_end",
            "observed_sleep_events", "linux_recommender_manifest",
        )})
        second_path = reports.root/"execution_integrity/second_pass_summary.json"
        if second_path.is_file():
            second = reports.json("execution_integrity/second_pass_summary.json",
                                  ["requests", "utc_first_warmup", "utc_last_end", "observed_sleep_events"])
            st.json({k: second[k] for k in ("requests", "utc_first_warmup", "utc_last_end", "observed_sleep_events")})
        st.caption(f"Replacement windows recorded across passes: {len(replacement_windows)}.")
    with st.expander("Experimental limitations and audit text"):
        st.markdown("\n".join(f"- {line}" for line in summary.get("limitations", [])))
        plain_links = re.sub(r"\[([^\]]+)\]\(execution_integrity/[^)]+\)", r"\1", audit_md)
        st.markdown(plain_links)
        st.download_button("Download execution audit", audit_md, "EXECUTION_INTEGRITY.md", "text/markdown")
