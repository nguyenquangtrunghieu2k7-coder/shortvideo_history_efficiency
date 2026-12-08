import streamlit as st

from dashboard.components.layout import heading
from dashboard.data_loader import SUITES
from dashboard.metrics import benchmark_totals, relative_improvement


def render(reports):
    sums = {label: reports.summary(path) for label, path in SUITES.items()}
    quality, _ = reports.quality()
    quality = quality.set_index("profile")
    budget, full = quality.loc["budget_30"], quality.loc["fixed_2048"]
    saved = relative_improvement(budget.test_mean_tokens, full.test_mean_tokens)
    totals = benchmark_totals(list(sums.values()))

    heading(
        "Global Policy v1",
        "Short-video recommendation · Reduce history processing while retaining ranking quality.",
    )
    st.caption("RESEARCH OVERVIEW")
    for column, (label, value) in zip(st.columns(4), [
        ("Measured requests", f"{totals['requests']:,}"), ("Request errors", f"{totals['errors']:,}"),
        ("Maximum score delta", f"{totals['max_score_delta']:.2e}"),
        ("Environments", str(totals["environments"])),
    ]):
        column.metric(label, value)
    st.caption("Totals cover the quick and full Docker and Cloud Sensitivity suites. Corrected rows count once.")

    st.subheader("Serving architecture", anchor=False)
    st.html("""
    <div class="architecture" aria-label="Global Policy serving flow, read in order">
      <article><strong>Compile the policy</strong><p>Operator preferences and a validation calibration table define a fixed history cap or two-budget mixture.</p></article>
      <article><strong>Assign a budget</strong><p>A stable hash of the authenticated request’s history key selects one budget from the compiled plan.</p></article>
      <article><strong>Retrieve recent history</strong><p>One indexed, bounded lookup in the signed SQLite snapshot returns recent tokens.</p></article>
      <article><strong>Score with the frozen ranker</strong><p>The M4 ranker scores the candidate using the retrieved tokens and returns resource counters.</p></article>
    </div>
    """)
    st.caption("The benchmark also tests a separate bounded-recent storage service over Docker RPC.")

    st.subheader("Recorded findings", anchor=False)
    st.markdown(
        f"- **Budget-30** used {saved:.1f}% fewer mean history tokens than Full-2048 on the offline test "
        f"set, with an absolute AUC change of {budget.auc - full.auc:+.4f}.\n"
        + "- **q0.9 and Fixed-50** use the same recent-50 action. Their offline quality and resource rows coincide.\n"
        + f"- The full suites measured **{sums['Full Docker']['requests']:,} Docker** and "
        f"**{sums['Full Cloud Sensitivity']['requests']:,} Cloud Sensitivity** requests after audit corrections."
    )
    audit = sums["Full Cloud Sensitivity"]["execution_integrity"]
    st.subheader("Experimental scope", anchor=False)
    st.write(
        "Offline quality uses a reused exploratory test set with overlapping train and test time ranges. Serving benchmarks replay a smaller frozen sample "
        "on one host. Cloud Sensitivity uses controlled storage-link delays in local Docker. "
        "Linear MACs and logical bytes are resource proxies."
    )
    st.info(
        f"The Cloud Sensitivity audit archives and replaces {audit['original_trials_replaced']} flagged trials. "
        f"Unresolved flagged timing windows: {audit['retained_trials_with_uncertain_overlap']}."
    )
    st.caption("Sources: quality_cost.csv, the four suite summaries, and EXECUTION_INTEGRITY.md.")
