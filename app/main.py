"""
The Diversified Return Mandate — the client app (the version we present and deploy).

Run from the repository's root folder, so Streamlit uses the theme in .streamlit/config.toml:
    streamlit run app/main.py

The app never computes anything itself: every number comes from ``pension_mandate.app_api``
through ``ui/backend.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Diversified Return Mandate", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

from ui import backend, state  # noqa: E402
from ui.style import inject_css  # noqa: E402
from views import (method_qa, our_mandate, our_strategy, safety_history,  # noqa: E402
                   what_to_expect, whole_fund, your_plan)

inject_css()
backend.warm_up()          # the slow results, once per server start
state.init_state()

pages = {
    "Your situation": [
        st.Page(your_plan.render, title="Your plan", icon="🏛️", default=True),
    ],
    "Our proposal": [
        st.Page(our_mandate.render, title="Our mandate", icon="🧩", url_path="our-mandate"),
        st.Page(our_strategy.render, title="Our strategy", icon="🗓️", url_path="our-strategy"),
    ],
    "The evidence": [
        st.Page(what_to_expect.render, title="What to expect", icon="🎯", url_path="what-to-expect"),
        st.Page(safety_history.render, title="Safety & history", icon="🛡️", url_path="safety-history"),
        st.Page(whole_fund.render, title="Your whole fund", icon="🏦", url_path="whole-fund"),
    ],
    "Reference": [
        st.Page(method_qa.render, title="Method & Q&A", icon="❓", url_path="method-qa"),
    ],
}
nav = st.navigation(pages)
state.sidebar()
nav.run()
