"""Shared Plotly styling, series identities, units, and export settings."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.metrics import HIGHLIGHTS, pareto_mask

INK = "#212432"
MUTED = "#50586A"
INDIGO = "#51448B"
TEAL = "#08786F"
LABELS = {
    "profile": "Policy", "workers": "Concurrent workers", "environment": "Environment",
    "repeat": "Repeat", "test_mean_tokens": "Mean history tokens / request",
    "mean_tokens": "Mean history tokens / request", "mean_bytes": "Mean logical payload (B / request)",
    "mean_logical_bytes": "Mean logical payload (B / request)",
    "mean_macs": "Mean linear MACs / request", "p50_ms": "p50 latency (ms)",
    "p95_ms": "p95 latency (ms)", "p99_ms": "p99 latency (ms)",
    "rps": "Throughput (requests/s)", "mean_injected_ms": "Mean injected delay (ms / request)",
    "mean_rpc_body_bytes": "Mean RPC JSON body (B / request)", "wall_s": "Trial duration (s)",
    "auc": "AUC", "gauc": "gAUC", "logloss": "Log loss",
    "container_cpu_pct_of_one_core": "Container CPU (% of one core)",
    "process_peak_sampled_rss_bytes": "Sampled process peak RSS (bytes)",
    "mean_selector_ms": "Selector (ms)", "mean_storage_ms": "Storage (ms)", "mean_model_ms": "Model (ms)",
}
NAMES = {
    **{f"fixed_{k}": f"Fixed-{k}" for k in (0, 1, 5, 10, 20, 50, 100, 2048)},
    **{f"budget_{k}": f"Budget-{k}" for k in (5, 10, 20, 30, 50, 100)},
    "fixed_2048": "Full-2048", "cap50": "Cap-50",
}
COLORS = {
    "fixed_50": "#57438F", "fixed_2048": "#303F58", "budget_30": "#057D73",
    "budget_50": "#2B60A0", "q0.9": "#B25338", "cap50": "#86642C",
    "q0": "#677587", "q0.25": "#756C85", "q0.5": "#536A74", "q0.75": "#674982",
    "q0.95": "#8A5F7A", "q0.99": "#93662D", "q1": "#1A5564",
    "fixed_0": "#717D88", "fixed_1": "#776E68", "fixed_5": "#64918B",
    "fixed_10": "#7880A3", "fixed_20": "#51766B", "fixed_100": "#91668E",
    "budget_5": "#8F6F5C", "budget_10": "#5C8093", "budget_20": "#488578",
    "budget_100": "#6F5A9B",
}
DISPLAY_COLORS = {NAMES.get(p, p): color for p, color in COLORS.items()}
SYMBOLS = dict(zip(HIGHLIGHTS, ("square", "diamond", "circle", "triangle-up", "x")))


def name(profile):
    return NAMES.get(profile, profile)


def show(fig, key, *, height=365):
    fig.update_layout(
        template="plotly_white", height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF", font=dict(color=INK, size=13, family="Arial, sans-serif"),
        margin=dict(l=10, r=12, t=20, b=18), legend=dict(
            title_text="", orientation="h", y=-0.25, x=0, font=dict(size=12), maxheight=0.24,
        ),
    )
    fig.update_xaxes(automargin=True, gridcolor="#EBEDF2", zeroline=False)
    fig.update_yaxes(automargin=True, gridcolor="#EBEDF2", zeroline=False)
    st.plotly_chart(
        fig, theme=None, key=key, width="stretch",
        config={"displaylogo": False, "responsive": True,
                "toImageButtonOptions": {"format": "svg", "filename": key}},
    )


def policy_plot(frame, x, y, *, kind="line", **kwargs):
    plot = {"line": px.line, "bar": px.bar, "scatter": px.scatter}[kind]
    data = frame.assign(profile=frame.profile.map(name))
    options = {"markers": True} if kind == "line" else {}
    return plot(data, x=x, y=y, color="profile", labels=LABELS,
                color_discrete_map=DISPLAY_COLORS, **options, **kwargs)


def frontier_chart(frame, x, y):
    higher = y != "logloss"
    efficient = frame.loc[pareto_mask(frame, x, y, higher_is_better=higher)]
    frontier = efficient.sort_values(x).drop_duplicates([x, y])
    fig = go.Figure(go.Scatter(
        x=frontier[x], y=frontier[y], mode="lines", name="Empirical frontier",
        line=dict(color="#596375", width=2, dash="dot"), hoverinfo="skip",
    ))
    for profile in [*frame.loc[~frame.profile.isin(HIGHLIGHTS), "profile"],
                    *(p for p in HIGHLIGHTS if p in frame.profile.values)]:
        row = frame.loc[frame.profile.eq(profile)].iloc[0]
        coincident = ", ".join(frame.loc[frame[x].eq(row[x]) & frame[y].eq(row[y]), "profile"].map(name))
        fig.add_scatter(
            x=[row[x]], y=[row[y]], mode="markers", name=name(profile),
            showlegend=profile in HIGHLIGHTS,
            marker=dict(color=COLORS.get(profile, MUTED), symbol=SYMBOLS.get(profile, "circle-open"),
                        size=7 if profile == "q0.9" else 11 if profile in HIGHLIGHTS else 7),
            hovertemplate=f"<b>{name(profile)}</b><br>{LABELS[x]}: %{{x:,.3f}}"
                          f"<br>{LABELS[y]}: %{{y:.6f}}<br>At this point: {coincident}<extra></extra>",
        )
    return fig.update_layout(xaxis_title=LABELS[x], yaxis_title=LABELS[y])


def mixture_chart(plans):
    fig = go.Figure()
    for profile, plan in plans.items():
        for key, share, opacity in (("k_a", 1-plan["prob_b"], 1), ("k_b", plan["prob_b"], 0.53)):
            if share:
                fig.add_bar(
                    x=[share], y=[name(profile)], orientation="h", showlegend=False,
                    marker=dict(color=COLORS.get(profile, MUTED), opacity=opacity),
                    text=[f"K={plan[key]}"] if share >= 0.12 else None,
                    hovertemplate=f"{name(profile)} · K={plan[key]}<br>Mixture share: %{{x:.2%}}<extra></extra>",
                )
    return fig.update_layout(
        barmode="stack", xaxis=dict(title="Assigned share", tickformat=".0%", range=[0, 1]),
        yaxis=dict(autorange="reversed"),
    )


def heatmap(frame, environments):
    values = frame.pivot(index="profile", columns="environment", values="improvement").reindex(columns=environments)
    values.index = values.index.map(name)
    limit = max(float(values.abs().max().max()), 1) if values.notna().any().any() else 1
    return go.Figure(go.Heatmap(
        z=values.to_numpy(), x=values.columns, y=values.index,
        zmin=-limit, zmax=limit, colorscale=["#B56F58", "#F6F5F2", "#278477"],
        text=values.map(lambda x: f"{x:+.1f}%" if x == x else "—").to_numpy(),
        texttemplate="%{text}", hoverongaps=False,
        hovertemplate="%{y} · %{x}<br>Relative improvement: %{z:+.2f}%<extra></extra>",
        colorbar=dict(title="Change (%)", thickness=12),
    )).update_layout(xaxis_title="Environment", yaxis=dict(autorange="reversed"))
