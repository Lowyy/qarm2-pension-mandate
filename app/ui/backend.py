"""
The ONLY place the app talks to the maths: ``pension_mandate.app_api`` (from ../src).

If the model cannot be loaded, the app stops with the error: it never shows made-up numbers.

Every call goes through ``call()``, which caches results on the exact inputs, so moving a
slider back to an earlier value is instant. ``warm_up()`` runs the slow calculations once at
start-up, so no page makes the viewer wait.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, replace
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pension_mandate import app_api as api  # noqa: E402

Inputs = api.Inputs
CASES: dict[str, str] = api.CASES
SLEEVES: list[str] = list(api.SLEEVES)


@st.cache_resource
def defaults() -> "Inputs":
    return api.default_inputs()


@st.cache_data(show_spinner="Running the numbers…", max_entries=200)
def _cached(fn_name: str, inputs: dict, kwargs: tuple):
    return getattr(api, fn_name)(api.Inputs(**inputs), **dict(kwargs))


@st.cache_data(max_entries=20)
def _cached_noinput(fn_name: str):
    return getattr(api, fn_name)()


def call(fn_name: str, inp: "Inputs", **kwargs):
    """Call ``api.<fn_name>(inp, **kwargs)``, cached on the inputs."""
    return _cached(fn_name, asdict(inp), tuple(sorted(kwargs.items())))


def static(fn_name: str):
    """Call an API function that takes no inputs (e.g. guidelines, strategy_record)."""
    return _cached_noinput(fn_name)


def with_changes(inp: "Inputs", **changes) -> "Inputs":
    return replace(inp, **changes)


@st.cache_resource(show_spinner="Preparing the simulations and the history (first start only)…")
def warm_up() -> bool:
    """Compute the default proposal's slow results once, when the app starts."""
    inp = defaults()
    for name in ("backtest", "compare_cases", "whole_fund", "crisis_replays", "compliance", "optimizer_comparison"):
        call(name, inp)
    for case in CASES:
        call("whole_fund", with_changes(inp, case=case))
    return True
