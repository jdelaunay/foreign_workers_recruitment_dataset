"""Backwards-compatible entry point.

The implementation now lives in the :mod:`profile_generation` package. This
module re-exports the public API and keeps ``python generate_applicant_profiles.py``
working; the package is also runnable via ``python -m profile_generation``.
"""

from profile_generation import (  # noqa: F401
    check_coherence,
    enforce_coherence,
    generate_applicant_profile,
)
from profile_generation.cli import main

if __name__ == "__main__":
    main()
