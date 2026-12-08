import pandas as pd
import streamlit as st

from dashboard.charts import LABELS, frontier_chart, mixture_chart, name, show
from dashboard.components.layout import heading, table
from dashboard.components import scientific_frontier
from dashboard.metrics import BASELINES, HIGHLIGHTS, equivalent_policies, quality_difference, relative_improvement

QUALITY_METRICS = ["auc", "gauc", "logloss"]
COSTS = {
    "test_mean_tokens": "History tokens", "mean_macs": "Linear MACs", "mean_bytes": "Logical payload bytes",
}


def render(reports):
    quality, plans = reports.quality()
    heading("Quality–Cost Trade-off", "Offline ranking quality and per-request history resource proxies.")
    st.caption(
        "Exploratory reused test set. AUC measures ranking discrimination. gAUC weights per-user AUC by "
        "request count for users with both labels. Log loss measures probabilistic error. The frontier minimizes resource use and log loss "
        "or maximizes AUC and gAUC."
    )
    with st.sidebar:
        st.divider()
        metric = st.selectbox("Quality metric", QUALITY_METRICS, format_func=LABELS.get)
        cost = st.selectbox("Resource axis", COSTS, format_func=COSTS.get)
        baseline = st.selectbox("Reference policy", BASELINES, format_func=name)

    st.subheader(f"{LABELS[metric]} and {COSTS[cost].lower()}", anchor=False)
    show(frontier_chart(quality, cost, metric), f"quality-{metric}-{cost}")
    groups = equivalent_policies(quality, plans)
    st.caption(
        "Equivalent compiled assignments on the full grid · "
        + "  |  ".join(" = ".join(map(name, group)) for group in groups)
    )
    st.write("q0.9, Cap-50 and Fixed-50 select the same recent-50 action.")

    st.subheader("Comparison with " + name(baseline), anchor=False)
    profiles = st.multiselect("Policies in table", list(quality.profile), default=list(HIGHLIGHTS), format_func=name)
    reference = quality.set_index("profile").loc[baseline]
    rows = []
    for row in quality.loc[quality.profile.isin(profiles)].to_dict("records"):
        rows.append({
            "Policy": name(row["profile"]),
            **{LABELS[m]: row[m] for m in QUALITY_METRICS},
            f"Absolute Δ {LABELS[metric]}": quality_difference(row[metric], reference[metric]),
            **{f"{label} saved (%)": relative_improvement(row[m], reference[m]) for m, label in COSTS.items()},
        })
    if rows:
        table(pd.DataFrame(rows).round(6))
    else:
        st.info("Select policies to compare.")
    st.caption(
        "Absolute quality change is policy minus reference. A positive log-loss change means higher error. "
        "Positive resource savings mean lower use relative to the selected reference."
    )

    st.subheader("Compiled budget mixtures", anchor=False)
    options = {row["profile"]: row for row in quality.to_dict("records")} | plans
    selected = st.multiselect("Mixture policies", list(options), list(HIGHLIGHTS), format_func=name)
    if selected:
        subset = {p: options[p] for p in selected}
        show(mixture_chart(subset), "compiled-mixtures", height=max(255, 42 * len(subset) + 110))
        table(pd.DataFrame([
            {"Policy": name(p), "k_a": plan["k_a"], "k_b": plan["k_b"],
             "Probability of k_b": plan["prob_b"], "Expected validation tokens": plan.get("expected_tokens", plan.get("expected_validation_tokens"))}
            for p, plan in subset.items()
        ]).round(6))
    st.caption(
        "Shading separates k_a and k_b within each policy. Mixture expectations use validation, "
        "and the trade-off chart above uses offline test measurements. Sources: quality_cost.csv and compiled_plans.json."
    )

    st.divider()
    scientific_frontier.render(reports)
