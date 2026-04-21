"""
utils/helpers.py
----------------
Shared utility functions used across the app.
"""

import numpy as np


def risk_level(prob: float) -> str:
    """Convert default probability to risk category."""
    if prob < 0.3:
        return "Low"
    elif prob < 0.6:
        return "Medium"
    else:
        return "High"


def risk_color(level: str) -> str:
    """Return hex color for risk level."""
    return {"Low": "#22c55e", "Medium": "#f59e0b", "High": "#ef4444"}.get(level, "#888")


def format_currency(value: float) -> str:
    return f"${value:,.0f}"


def pct(value: float) -> str:
    return f"{value*100:.1f}%"
