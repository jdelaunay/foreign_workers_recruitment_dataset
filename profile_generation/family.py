"""Marital status and children sampling."""

import random

from .constants import MARITAL_STATUS_OPTIONS


def get_marital_status():
    return random.choice(MARITAL_STATUS_OPTIONS)


def get_children_ages(dependent_children):
    if dependent_children <= 0:
        return None
    return [random.randint(0, 20) for _ in range(dependent_children)]
