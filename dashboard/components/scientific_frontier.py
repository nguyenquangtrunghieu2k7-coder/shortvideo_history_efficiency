"""Unified offline and measured frontiers from the final scientific report."""

import plotly.express as px
import streamlit as st

from dashboard.charts import COLORS, LABELS, show
from dashboard.components.layout import table

PREFIX = "scientific_evaluation/frontier"
RESOURCE_LABELS = {
    "read_tokens": "Read tokens/request", "model_tokens": "Model tokens/request",
    "linear_macs": "Linear MACs/request", "logical_bytes": "Logical bytes/request",
    "summary_rows": "Summary rows/request", "summary_payload_bytes": "Summary payload bytes/request", "normalized_cost": "Normalized resource index",
    "cpu_seconds_per_request": "Process CPU seconds/request",
    "container_cpu_pct_of_one_core": "Container CPU (% of one core)",
    "process_peak_sampled_rss_bytes": "Sampled process RSS (bytes)",
    "container_peak_sampled_bytes": "Sampled container memory (bytes)",
    "mean_rpc_body_bytes": "RPC JSON bytes/request",
}


def label(value):
    return RESOURCE_LABELS.get(value, LABELS.get(value, value))


def policy_colors(profiles):
    return {p: COLORS.get(
        p, COLORS.get(p.replace("global_", "", 1),
                      COLORS.get(p.replace("recent_", "fixed_", 1), "#65788A"))) for p in profiles}


def render(reports):
    st.subheader("Scientific evaluation frontiers", anchor=False)
    scope = st.radio("Comparison scope", ["Offline algorithmic", "Measured system"], horizontal=True)
    metric = st.selectbox("Scientific quality metric", ["auc", "gauc", "logloss"], format_func=LABELS.get)
    schema = ["policy", "quality_metric", "resource_metric", "quality", "resource", "non_dominated"]
    if scope == "Offline algorithmic":
        design = st.selectbox("Algorithmic comparison", ["Canonical configurations", "Extended exploratory grid"])
        file = "algorithmic_canonical_pareto" if design.startswith("Canonical") else "algorithmic_extended_pareto"
        data = reports.csv(f"{PREFIX}/{file}.csv", schema)
        st.caption(
            "Frozen 6,455-example replay. Includes the extended fixed grid, matched adaptive configurations, "
            "Global and semantic, random, pruning, merging and hybrid results."
        )
    else:
        data = reports.csv(f"{PREFIX}/measured_canonical_pareto.csv",
                           ["profile", "suite", "environment", "workers", "quality_sample", "quality_origin", *schema[1:]]).rename(columns={"profile":"policy"})
        suite = st.selectbox("Measured system suite", list(data.suite.unique()))
        data = data.loc[data.suite.eq(suite)]
        first, second = st.columns(2)
        with first:
            env = st.selectbox("Measured environment", list(data.environment.unique()))
        with second:
            workers = st.selectbox("Matched workers", sorted(data.loc[data.environment.eq(env), "workers"].unique()))
        data = data.query("environment == @env and workers == @workers")
        count = int(data.quality_sample.iloc[0])
        origin = data.quality_origin.iloc[0]
        st.caption(f"Quality and runtime align on {count:,} examples ({origin}). "
                   "Latency shown across repeats is a median of trial summaries. Native and Docker measurements stay separate.")
    data = data.loc[data.quality_metric.eq(metric)]
    fields = list(data.resource_metric.unique())
    axis = st.selectbox("Scientific resource or performance metric", fields, format_func=label)
    selected = data.loc[data.resource_metric.eq(axis)].copy()
    if st.checkbox("Show frontier points only", value=False, key="scientific-only-pareto"):
        selected = selected.loc[selected.non_dominated]
    selected["Frontier"] = selected.non_dominated.map({True: "Non-dominated", False: "Dominated"})
    fig = px.scatter(selected, x="resource", y="quality", color="policy", symbol="Frontier",
                     color_discrete_map=policy_colors(selected.policy),
                     labels={"resource":label(axis),"quality":LABELS[metric],"policy":"Policy"},
                     hover_data=[x for x in ("family","engine","exact_score_resource_equivalence") if x in selected])
    fig.update_layout(showlegend=scope=="Measured system" and len(selected)<=10)
    show(fig, "scientific-quality-resource")
    st.caption("Dominance uses lower resource consumption and latency, higher throughput, higher AUC/gAUC, and lower log loss.")
    with st.expander("Scientific frontier values"):
        cols = ["policy", *[c for c in ("family", "engine", "exact_score_resource_equivalence") if c in selected],
                "resource", "quality", "Frontier"]
        table(selected[cols].round(7), {"resource":label(axis),"quality":LABELS[metric],"policy":"Policy"})
