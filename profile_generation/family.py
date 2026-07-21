"""Marital status and children sampling."""

import random

from .constants import MARITAL_STATUS_OPTIONS


def get_marital_status():
    return random.choice(MARITAL_STATUS_OPTIONS)


def get_children_ages(dependent_children, parent_age):
    """Ages of dependent children: minors (<= 18) with a 20-45 year gap to the
    parent. Returns None when there are no children or the parent is too old
    (or too young) to have a dependent minor child."""
    if dependent_children <= 0:
        return None
    low = max(0, parent_age - 45)
    high = min(18, parent_age - 20)
    if high < low:
        return None
    return [random.randint(low, high) for _ in range(dependent_children)]
