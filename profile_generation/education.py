"""Education level and French-degree sampling."""

import random

from .constants import EDUCATION_DISTRIBUTION


def get_education_level():
    return random.choices(
        list(EDUCATION_DISTRIBUTION.keys()),
        weights=list(EDUCATION_DISTRIBUTION.values()),
        k=1,
    )[0]


def degree_obtained_in_france(education, country_of_residence, time_in_france):
    """Whether the applicant's highest degree was obtained in France (diplome_france).
    Impossible without a diploma; likelier the longer the applicant has lived in
    France, and low (but non-zero) for those still residing abroad."""
    if education == "No diploma":
        return False
    if country_of_residence == "France":
        # ~0.35 on arrival, rising toward ~0.75 after ~10 years in France.
        p = 0.35 + min(time_in_france, 10) * 0.04
    else:
        p = 0.10  # studied in France then left
    return random.random() < p
