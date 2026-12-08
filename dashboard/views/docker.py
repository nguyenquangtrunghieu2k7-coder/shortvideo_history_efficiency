import plotly.express as px
import streamlit as st

from dashboard.charts import INDIGO, LABELS, TEAL, name, policy_plot, show
from dashboard.components.layout import QUANTILES, filters, heading, table
from dashboard.metrics import relative_performance

RESOURCES = ("mean_tokens", "mean_macs", "mean_logical_bytes")


def render(reports):
    benchmark = reports.benchmark("docker_benchmark")
    profiles, workers, latency, baseline = filters(benchmark.comparison)
    selected = benchmark.comparison.query("profile in @profiles and workers in @workers").sort_values("workers")
    trials = benchmark.trials.query("profile in @profiles and workers in @workers")
    heading("Docker Performance", "Canonical Global serving on the host’s local Docker engine.")
    st.caption(QUANTILES)

    st.subheader("Latency and throughput", anchor=False)
    left, right = st.columns(2)
    with left:
        show(policy_plot(selected, "workers", latency).update_xaxes(dtick=1), "docker-latency")
    with right:
        show(policy_plot(selected, "workers", "rps").update_xaxes(dtick=1), "docker-throughput")

    st.subheader("Stage timings and resource use", anchor=False)
    worker = st.selectbox("Worker count for breakdown", sorted(workers), key="docker-breakdown-workers")
    sample = selected.loc[selected.workers.eq(worker)].copy()
    stages = ["mean_selector_ms", "mean_storage_ms", "mean_model_ms"]
    stage_data = sample[["profile", *stages]].melt(id_vars="profile", var_name="Stage", value_name="Time (ms)")
    stage_data["profile"] = stage_data.profile.map(name)
    stage_data["Stage"] = stage_data.Stage.map(LABELS)
    left, right = st.columns(2)
    with left:
        fig = px.bar(
            stage_data, x="profile", y="Time (ms)", color="Stage", barmode="group", labels=LABELS,
            color_discrete_sequence=[INDIGO, TEAL, "#64748B"],
        )
        show(fig, "docker-stages")
        st.caption("Each stage shows the median of its trial-level mean timings.")
    with right:
        resource = st.selectbox("Resource metric", RESOURCES, format_func=LABELS.get)
        show(policy_plot(sample, "profile", resource, kind="bar").update_layout(showlegend=False), "docker-resource")

    st.subheader("Variability across repeats", anchor=False)
    variable = st.selectbox("Trial metric", [latency, "rps", "wall_s"], format_func=LABELS.get)
    distribution = trials.sort_values("repeat").assign(
        Configuration=lambda f: f.profile.map(name) + " · " + f.workers.astype(str) + " workers"
    )
    fig = policy_plot(distribution, "Configuration", variable, kind="scatter", hover_data=["repeat", "workers"])
    fig.update_traces(marker=dict(size=9, opacity=0.75))
    show(fig, "docker-repeat-variability", height=415)

    st.subheader("Matched baseline comparison", anchor=False)
    comparison_metric = st.selectbox(
        "Relative metric", [latency, "rps", *RESOURCES], format_func=LABELS.get, key="docker-relative-metric",
    )
    relative = relative_performance(
        selected, benchmark.comparison, baseline, comparison_metric, higher_is_better=comparison_metric == "rps",
    )
    relative["Relative improvement (%)"] = relative.improvement
    fig = policy_plot(relative, "workers", "Relative improvement (%)").update_xaxes(dtick=1)
    fig.add_hline(y=0, line_color="#687283", line_width=1)
    show(fig, "docker-relative")
    st.caption(f"Positive values are better relative to {name(baseline)} at the same worker count.")
    table(selected[["profile", "workers", "p50_ms", "p95_ms", "p99_ms", "rps"]]
          .assign(profile=lambda f: f.profile.map(name)).round(3), LABELS)
    st.caption("Sources: docker_benchmark/comparison.csv and docker_benchmark/trials.csv.")
