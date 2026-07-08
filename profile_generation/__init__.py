"""Synthetic foreign-worker applicant profile generation.

The package is split by domain:

- ``constants``  : enumerations, weighted distributions and reference data
- ``dates``      : date sampling and parsing helpers
- ``geography``  : nationality / residence / city / place of birth
- ``education``  : education level and French-degree sampling
- ``family``     : marital status and children
- ``presence``   : presence-in-France fields (first entry, entry visa)
- ``titles``     : titre-de-séjour selection, dates and objective
- ``coherence``  : enforce / check the coherence rules
- ``generator``  : assemble a full profile
- ``cli``        : command-line driver (generate, plot, save)
"""

from .coherence import _titre_category, check_coherence, enforce_coherence
from .constants import (
    CONTRACT_TYPE_OPTIONS,
    COUNTRIES,
    EDUCATION_DISTRIBUTION,
    ENTRY_VISA_TYPES,
    EU_EEA_SWISS_COUNTRIES,
    FAMILY_LINK_NATURE_OPTIONS,
    FAMILY_MEMBER_TITLE_OPTIONS,
    MARITAL_STATUS_OPTIONS,
    OBJECTIVE_PROCEDURE_OPTIONS,
    RESIDENCE_PURPOSE_OPTIONS,
)
from .generator import generate_applicant_profile

__all__ = [
    "generate_applicant_profile",
    "enforce_coherence",
    "check_coherence",
    "_titre_category",
    "COUNTRIES",
    "CONTRACT_TYPE_OPTIONS",
    "EDUCATION_DISTRIBUTION",
    "ENTRY_VISA_TYPES",
    "EU_EEA_SWISS_COUNTRIES",
    "FAMILY_LINK_NATURE_OPTIONS",
    "FAMILY_MEMBER_TITLE_OPTIONS",
    "MARITAL_STATUS_OPTIONS",
    "OBJECTIVE_PROCEDURE_OPTIONS",
    "RESIDENCE_PURPOSE_OPTIONS",
]
