import pandas as pd
import streamlit as st

from dashboard.charts import mixture_chart, show
from dashboard.components.layout import heading, table as display_table
from dashboard.metrics import calibration_resources, relative_improvement
from src.integration.global_policy import compile_policy, select
from src.integration.m5_selector import HEAD_MACS, TOKEN_MACS


def render(reports):
    calibration = reports.calibration()
    heading("Interactive Policy Explorer", "Compile an in-memory plan against the frozen validation calibration.")
    st.caption(
        f"Calibration expectations from {calibration['fit_requests']:,} validation requests. "
        "The explorer computes expected BCE and resources. Test AUC and serving performance require evaluation."
    )
    with st.sidebar:
        st.divider()
        q = st.slider("Quality weight", 0.0, 1.0, 0.9, step=0.01)
        use_average = st.checkbox("Limit average validation tokens", value=True)
        average = st.number_input(
            "Average token budget", min_value=0.0, max_value=2048.0,
            value=30.0, step=1.0, disabled=not use_average,
        )
        read = st.number_input("Maximum read tokens", min_value=0, max_value=2048, value=2048)
        with st.expander("Optional hard limits"):
            use_bytes = st.checkbox("Limit logical payload bytes")
            byte_limit = st.number_input("Maximum logical payload bytes", min_value=0, value=800, disabled=not use_bytes)
            use_macs = st.checkbox("Limit linear MACs")
            mac_limit = st.number_input("Maximum linear MACs", min_value=0, value=336096, disabled=not use_macs)
        with st.expander("Resource cost weights"):
            weights = [st.slider(label, 0.0, 10.0, 1.0, step=0.1) for label in (
                "History-token weight", "Logical-byte weight", "Linear-MAC weight",
            )]
    doc = {
        "revision": 1, "average_tokens": average if use_average else None,
        "preferences": {
            "quality_weight": q, "cost_weights": weights, "max_read_tokens": read,
            "max_logical_bytes": byte_limit if use_bytes else None,
            "max_linear_macs": mac_limit if use_macs else None,
        },
    }
    try:
        plan = compile_policy(calibration, doc)
    except ValueError as exc:
        st.warning(f"Compilation did not produce a feasible plan. {exc}.")
        return
    st.success("The compiler found a feasible plan under the selected caps.")
    cols = st.columns(3)
    cols[0].metric("Expected validation tokens", f"{plan['expected_tokens']:.2f}")
    cols[1].metric("Expected BCE", f"{plan['expected_bce']:.6f}")
    cols[2].metric("Expected normalized cost", f"{plan['expected_cost']:.4f}")
    st.caption(
        "BCE is binary cross-entropy. The cost index combines resources normalized by the nominal "
        "Fixed-50 token, byte and MAC denominators. Cost weight is one minus the quality weight."
    )
    st.subheader("Selected budget pair", anchor=False)
    show(mixture_chart({"Current plan": plan}), "explorer-mixture", height=190)
    active = [plan["k_a"]] if plan["prob_b"] == 0 else [plan["k_a"], plan["k_b"]]
    max_k = max(active)
    st.write(
        f"**k_a = {plan['k_a']}** with {(1-plan['prob_b']):.2%} probability · "
        f"**k_b = {plan['k_b']}** with {plan['prob_b']:.2%} probability."
    )
    st.caption(f"Maximum selected nominal footprint: {max_k:,} tokens, {16*max_k:,} logical bytes, "
               f"{HEAD_MACS+TOKEN_MACS*max(max_k, 1):,} linear MACs.")
    st.caption(f"Normalized resource weights (tokens / bytes / MACs): "
               f"{' / '.join(f'{x:.3f}' for x in plan['preferences']['cost_weights'])}.")

    st.subheader("Expected savings on validation", anchor=False)
    values = calibration_resources(calibration, plan)
    rows = {row["k"]: row for row in calibration["rows"]}
    records = []
    for k, label in ((50, "Fixed-50"), (2048, "Full-2048")):
        ref = rows[k]
        baseline = [ref["mean_tokens"], 16 * ref["mean_tokens"], ref["mean_macs"]]
        records.append({"Reference": label, **{
            f"{metric} saved (%)": relative_improvement(value, base)
            for (metric, value), base in zip(values.items(), baseline)
        }})
    display_table(pd.DataFrame(records).round(2))
    st.caption(f"Expected footprint per request: {values['Logical payload bytes']:,.2f} logical bytes "
               f"and {values['Linear MACs']:,.0f} linear MACs.")

    st.subheader("Stable assignment with synthetic keys", anchor=False)
    prefix = st.text_input("Synthetic key prefix", "demo-history", max_chars=48)
    count = st.slider("Synthetic keys to demonstrate", 4, 24, 8)
    keys = [f"synthetic:{prefix}:{i:02d}" for i in range(1, count+1)]
    display_table(pd.DataFrame({"Synthetic history key": keys, "Selected K": [select(plan, key) for key in keys]}))
    st.caption("The same key and compiled plan select the same K. A short synthetic list can differ from the expected mixture.")
