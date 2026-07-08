"""Presence-in-France fields: first entry date and entry visa type (guide, II)."""

import random
from datetime import datetime

import pandas as pd

from .constants import ENTRY_VISA_TYPES, EU_EEA_SWISS_COUNTRIES


def get_first_entry_date(time_in_france):
    """Date of first entry in France, roughly `time_in_france` years ago."""
    if time_in_france <= 0:
        return None
    today = datetime.now()
    days_ago = max(30, int(time_in_france * 365.25) + random.randint(-120, 120))
    return (today - pd.Timedelta(days=days_ago)).strftime("%Y-%m-%d")


def get_entry_visa_type(nationality, entered_france):
    """type_visa_entree. EU/EEA/Swiss nationals enter without a visa."""
    if not entered_france:
        return None
    if nationality in EU_EEA_SWISS_COUNTRIES:
        return "No visa required (free movement)"
    return random.choice(ENTRY_VISA_TYPES)
