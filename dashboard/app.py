"""Local read-only research dashboard. Run from the repository root."""

from pathlib import Path
import sys

import streamlit as st

# Streamlit can execute the script with dashboard/ as the first import location.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard.components.layout import STYLE
from dashboard.data_loader import ReportError, Reports
from dashboard.views import cloud, docker, explorer, integrity, overview, quality, scalability

PAGES = {
    "Research Overview": overview.render,
    "Dataset & Scalability": scalability.render,
    "Quality–Cost Trade-off": quality.render,
    "Docker Performance": docker.render,
    "Cloud Sensitivity": cloud.render,
    "Interactive Policy Explorer": explorer.render,
    "Experimental Integrity": integrity.render,
}


def main():
    st.set_page_config(page_title="Global Policy v1 | Research Dashboard", layout="wide")
    st.html(STYLE)
    with st.sidebar:
        st.header("Global Policy v1", anchor=False)
        st.caption("Short-video history efficiency")
        page = st.radio("Research dashboard", list(PAGES), key="page")
    try:
        PAGES[page](Reports())
    except (ReportError, KeyError, TypeError, ValueError) as exc:
        st.error(f"Could not display this report. {exc}")
        st.caption("Check the committed public files under reports/global_release_v1/.")


if __name__ == "__main__":
    main()
