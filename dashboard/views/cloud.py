import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.charts import INDIGO, LABELS, TEAL, heatmap, name, policy_plot, show
from dashboard.components.layout import QUANTILES, filters, heading, table, warn_timing
from dashboard.data_loader import ENVIRONMENTS
from dashboard.metrics import relative_performance


def render(reports):
    benchmark = reports.benchmark("cloud_sensitivity")
    windows, *_ = reports.audit()
    profiles, workers, latency, baseline = filters(benchmark.comparison)
    with st.sidebar:
        environments = st.multiselect("Environments", ENVIRONMENTS, default=list(ENVIRONMENTS))
    environments = [e for e in ENVIRONMENTS if e in environments]
    heading(
        "Cloud Sensitivity",
        "Controlled storage-link emulation on local Docker. RPC scenarios use a separate storage container.",
    )
    st.caption("These measurements describe the local lab. The lab uses per-flow delay and no public-cloud deployment.")
    table(pd.DataFrame([
        {"Environment": s["environment"], "Storage path": "Direct SQLite" if s["environment"] == "local_direct" else "Docker RPC",
         "Added RTT (ms)": s["rtt_ms"], "Per-flow rate": (
             f"{s['mbps']:g} Mbps" if s["mbps"] is not None else
             "Unlimited" if s["environment"] == "rpc_loopback" else "Direct access"
         )}
        for s in benchmark.summary["scenarios"]
    ]))
    if not environments:
        st.info("Select at least one environment.")
        return

    selected = benchmark.comparison.query(
        "profile in @profiles and workers in @workers and environment in @environments"
    ).sort_values("workers")
    worker = st.selectbox("Worker count for environment comparisons", sorted(workers), key="cloud-env-workers")
    by_environment = selected.loc[selected.workers.eq(worker)].copy()
    by_environment["environment"] = pd.Categorical(by_environment.environment, environments, ordered=True)
    by_environment = by_environment.sort_values("environment")

    st.subheader("Latency across network conditions", anchor=False)
    warn_timing(by_environment, windows)
    st.caption(QUANTILES)
    show(policy_plot(by_environment, "environment", latency), "cloud-latency")

    st.subheader("Throughput versus concurrency", anchor=False)
    flow = st.selectbox("Environment for throughput", environments)
    throughput = selected.loc[selected.environment.eq(flow)]
    warn_timing(throughput, windows)
    show(policy_plot(throughput, "workers", "rps").update_xaxes(dtick=1), "cloud-throughput")

    st.subheader("Payload and injected delay", anchor=False)
    policy = st.selectbox("Policy for payload and delay", profiles, format_func=name)
    payload = by_environment.loc[by_environment.profile.eq(policy)]
    payload_columns = ["mean_logical_bytes", "mean_rpc_body_bytes"]
    payload = payload.melt(id_vars=["environment", "profile", "mean_injected_ms"], value_vars=payload_columns,
                           var_name="Payload measure", value_name="Bytes / request")
    payload["Payload measure"] = payload["Payload measure"].map(
        {"mean_logical_bytes": "Logical token payload", "mean_rpc_body_bytes": "RPC JSON body"}
    )
    left, right = st.columns(2)
    with left:
        fig = px.bar(payload, x="environment", y="Bytes / request", color="Payload measure", barmode="group",
                     color_discrete_sequence=[INDIGO, TEAL], labels=LABELS)
        show(fig, "cloud-payload")
    with right:
        delay = payload.drop_duplicates("environment")
        show(policy_plot(delay, "environment", "mean_injected_ms", kind="bar").update_layout(showlegend=False),
             "cloud-delay")
    st.caption(
        "Logical payload counts retrieved token records. RPC JSON body bytes include request and response bodies. "
        "Direct storage has no RPC body. Injected delay is the configured RTT plus the body transmission time."
    )

    st.subheader("Relative efficiency", anchor=False)
    metric = st.selectbox(
        "Heatmap metric", [latency, "rps", "mean_tokens", "mean_logical_bytes", "mean_rpc_body_bytes"],
        format_func=LABELS.get, key="cloud-heatmap-metric",
    )
    relative = relative_performance(
        by_environment, benchmark.comparison, baseline, metric, higher_is_better=metric == "rps",
    )
    if metric in (latency, "rps"):
        warn_timing(by_environment, windows)
    show(heatmap(relative, environments), "cloud-relative-heatmap", height=max(335, len(profiles) * 37 + 120))
    st.caption(
        f"Reference: {name(baseline)} at {worker} worker(s) in each environment. "
        "Positive values mean improvement. A blank cell indicates a zero reference value."
    )
    st.caption("Sources: corrected cloud_sensitivity/comparison.csv, suite summary, and execution-integrity trial windows.")
