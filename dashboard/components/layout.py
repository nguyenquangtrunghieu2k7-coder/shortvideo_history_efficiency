"""Page layout and shared benchmark controls."""

import streamlit as st

from dashboard.charts import LABELS, name
from dashboard.metrics import BASELINES, HIGHLIGHTS, timing_caveat

QUANTILES = "Aggregate latency uses the median of per-trial quantiles. Trial views show each repeat separately."

STYLE = """
<style>
.block-container {max-width: 1320px; padding-top: 3.4rem; padding-bottom: 4rem;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .8rem;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
.architecture {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1rem;}
.architecture article {padding: 1rem; border-top: 3px solid #51448b;
  background: #efedf6; border-radius: 0 0 .35rem .35rem; position: relative;}
.architecture article:nth-child(n+3) {border-color: #08786f; background: #e9f2ef;}
.architecture strong {display: block; margin-bottom: .3rem; color: #212432;}
.architecture p {margin: 0; color: #444c5b; font-size: .9rem;}
.architecture article:not(:last-child)::after {content: "→"; position: absolute;
  color: #596375; top: 40%; right: -.92rem; width: .86rem; text-align: center;}
@media (max-width: 760px) {
  .block-container {padding: 3.4rem 1rem 2rem;}
  .architecture {grid-template-columns: 1fr; gap: .55rem;}
  .architecture article:not(:last-child)::after {content: none;}
  [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {min-width: min(100%, 15rem);}
}
</style>
"""


def heading(title, description):
    st.title(title, anchor=False)
    st.write(description)


def table(frame, labels=None, **kwargs):
    if labels:
        frame = frame.rename(columns=labels)
    st.dataframe(frame, hide_index=True, width="stretch", **kwargs)


def filters(comparison):
    policies = list(comparison.profile.unique())
    with st.sidebar:
        st.divider()
        profiles = st.multiselect(
            "Policies", policies, [p for p in HIGHLIGHTS if p in policies], format_func=name,
        )
        workers = st.multiselect(
            "Workers", sorted(comparison.workers.unique()),
            default=sorted(comparison.workers.unique()),
        )
        latency = st.selectbox("Latency quantile", ["p50_ms", "p95_ms", "p99_ms"], index=1, format_func=LABELS.get)
        baseline = st.selectbox("Reference policy", BASELINES, format_func=name)
    if not profiles or not workers:
        st.info("Select at least one policy and worker count.")
        st.stop()
    return profiles, workers, latency, baseline


def warn_timing(frame, windows):
    if warning := timing_caveat(frame, windows):
        st.warning(warning)
