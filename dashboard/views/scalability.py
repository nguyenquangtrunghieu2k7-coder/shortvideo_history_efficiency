"""Dataset and scalability evidence with separate experimental axes."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.charts import INDIGO, LABELS, TEAL, name, policy_plot, show
from dashboard.components.layout import heading, table

PREFIX = "scientific_evaluation"


def dataset(reports):
    stats = reports.csv(f"{PREFIX}/dataset/split_statistics.csv", ["protocol", "split", "rows", "users",
                         "positive_fraction", "history_mean", "history_median", "history_p95", "cap_fraction"])
    raw = reports.csv(f"{PREFIX}/dataset/raw_sources.csv", ["source", "rows", "items"])
    summary = reports.json(f"{PREFIX}/dataset/dataset_audit.json", ["snapshot", "eligible_random_examples"])
    total = raw.loc[raw.source.eq("all_logs")].iloc[0]
    figures = [
        ("Raw interactions", total.rows), ("Eligible examples", summary["eligible_random_examples"]),
        ("Stored histories", summary["snapshot"]["histories"]), ("Stored tokens", summary["snapshot"]["history_token_rows"]),
    ]
    for column, (label, value) in zip(st.columns(4), figures):
        column.metric(label, f"{value:,}")
    st.warning(
        "The split keys consumed by the frozen ranker have overlapping time ranges. "
        "The separate chronological Phase 7 membership includes previously consumed IDs. All quality remains exploratory."
    )
    protocol = st.selectbox("Split membership", list(stats.protocol.unique()), format_func=lambda v: v.replace("_", " ").title())
    columns = ["split", "rows", "users", "positive_fraction", "history_mean", "history_median", "history_p95", "cap_fraction"]
    table(stats.query("protocol == @protocol")[columns].round(4), {
        "split": "Split", "rows": "Examples", "users": "Users", "positive_fraction": "Positive fraction",
        "history_mean": "Mean tokens", "history_median": "Median tokens", "history_p95": "p95 tokens",
        "cap_fraction": "Fraction at 2048",
    })
    bins = reports.csv(f"{PREFIX}/dataset/history_distribution.csv",
                       ["protocol", "split", "lower_inclusive", "examples"])
    bins = bins.query("protocol == @protocol and split != 'all'").copy()
    bins["share"] = 100*bins.examples/bins.groupby("split").examples.transform("sum")
    show(px.line(bins, x="lower_inclusive", y="share", color="split", markers=True,
                 color_discrete_sequence=[INDIGO, TEAL, "#B25338"],
                 labels={"lower_inclusive":"History length bin (tokens)", "share":"Examples in bin (%)", "split":"Split"}),
         "science-history-distribution")
    st.caption("Source histories span the previous 24 hours and exclude events at the target timestamp. The point at 2048 is the cap bin.")


def scale(reports):
    p = f"{PREFIX}/scalability"
    full = reports.csv(f"{p}/diversity_summary.csv", ["profile", "requests", "unique_requests", "max_score_delta"])
    st.subheader("Full-test replay", anchor=False)
    st.write(
        f"{int(full.unique_requests.max()):,} distinct frozen examples and {int(full.requests.sum()):,} requests "
        "across four policies. This measured replay is distinct from dataset size and storage cardinality."
    )
    table(full[["profile", "unique_requests", "requests", "p95_ms", "rps", "max_score_delta"]]
          .assign(profile=lambda d: d.profile.map(name)), LABELS)
    st.subheader("Closed-loop concurrency", anchor=False)
    concurrent = reports.csv(f"{p}/concurrency_summary.csv", ["profile", "workers", "rps", "p95_ms"])
    field = st.selectbox("Concurrency metric", ["rps", "p50_ms", "p95_ms", "p99_ms", "mean_model_ms", "mean_storage_ms",
                        "container_cpu_pct_of_one_core", "process_peak_sampled_rss_bytes"],
                        format_func=lambda v: LABELS.get(v, v.replace("_", " ")))
    fig = policy_plot(concurrent.sort_values("workers"), "workers", field)
    show(fig.update_xaxes(tickvals=[1,4,8,16,32]), "science-closed")
    st.caption("Each point is the median of three 256-example trials. Model timing can include waiting for the inference lock.")

    st.subheader("Offered and sustained load", anchor=False)
    offered = reports.csv(f"{p}/offered_summary.csv", ["profile", "offered_rps", "achieved_rps_during_offering", "drop_pct"])
    sustained = reports.csv(f"{p}/sustained_windows.csv", ["profile", "offset_s", "rps", "p95_ms"])
    left, right = st.columns(2)
    with left:
        offered_field = st.selectbox("Offered-load outcome", ["achieved_rps_during_offering", "queue_p95_ms", "drop_pct"],
            format_func=lambda v: {"achieved_rps_during_offering":"Achieved rate", "queue_p95_ms":"p95 queue time", "drop_pct":"Dropped share"}[v])
        fig = policy_plot(offered, "offered_rps", offered_field)
        show(fig.update_xaxes(title="Offered rate (requests/s)").update_yaxes(title={
            "achieved_rps_during_offering":"Achieved rate (requests/s)", "queue_p95_ms":"p95 queue (ms)",
            "drop_pct":"Dropped arrivals (%)"}[offered_field]), "science-offered")
    with right:
        fig = policy_plot(sustained, "offset_s", "rps")
        show(fig.update_xaxes(title="Sustained window start (seconds)"), "science-sustained")
    table(offered[["profile", "offered", "admitted", "completed", "dropped", "errors", "timeouts", "queue_p95_ms"]]
          .assign(profile=lambda d: d.profile.map(name)))
    st.caption("Queue drops are offered arrivals that the bounded client queue could not admit. Sustained rates use 30-second bins.")

    st.subheader("Isolated storage cardinality", anchor=False)
    storage = reports.csv(f"{p}/storage_summary.csv", ["profile", "working_set", "scale", "histories", "snapshot_bytes", "p95_ms"])
    scope = st.selectbox("Storage working set", ["fixed", "spanning"])
    data = storage.query("working_set == @scope").copy()
    data["snapshot_mib"] = data.snapshot_bytes/1024**2
    table(data[["scale", "histories", "snapshot_mib", "profile", "rps", "p95_ms", "native_index_p95_ms"]]
          .assign(profile=lambda d: d.profile.map(name)).round(3), LABELS)
    fig = policy_plot(data.sort_values("scale"), "histories", "p95_ms")
    show(fig.update_xaxes(title="Stored histories"), "science-storage")
    st.caption("Expansion preserves frozen history distributions under synthetic keys. Native indexed lookup and Docker HTTP are separate measurements.")


def framework(reports):
    rows = reports.json(f"{PREFIX}/scalability/framework_generalization.json", ["datasets"])["datasets"]
    st.write("These recovered studies use each dataset's own Behavior checkpoint, vocabulary, report label and calibration.")
    data = []
    for r in rows:
        a = r["quality"]
        data.append({"Dataset": r["dataset"], "Label": r["label"], "Test examples": r["examples"]["test_requests"],
                     "Native HTTP requests": r["native_http_requests"], "Full AUC": a["full"]["auc"],
                     "Fixed-50 AUC": a["fixed50"]["auc"], "Global q0.9 AUC": a["global_q0.9"]["auc"],
                     "ExtraTrees q0.9 AUC": a["extra_trees_q0.9"]["auc"], "Branch commit": r["git_commit"][:12]})
    table(pd.DataFrame(data).round(6))
    st.caption("Cross-dataset scores use different label and exposure definitions. Interpret each dataset against its own controls.")


def render(reports):
    heading("Dataset & Scalability", "Verified dataset structure, targeted load experiments and framework-level reproduction.")
    tabs = st.tabs(["Dataset", "Serving and storage", "Cross-dataset evidence"])
    with tabs[0]:
        dataset(reports)
    with tabs[1]:
        scale(reports)
    with tabs[2]:
        framework(reports)
