"""Command-line driver: generate N profiles, plot distributions, save to JSON."""

import json
import os
import random
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

from .generator import generate_applicant_profile


def main(argv=None):
    argv = sys.argv if argv is None else argv
    from utils import plot_functions

    random.seed(42)
    np.random.seed(42)
    nb_applicants = int(argv[1]) if len(argv) > 1 else 100
    applicants = [
        generate_applicant_profile()
        for _ in tqdm(range(nb_applicants), desc="Generating applicant profiles")
    ]
    # Create img directory if it doesn't exist
    os.makedirs("img", exist_ok=True)

    # Prepare data for plotting
    df = pd.DataFrame(applicants)
    date = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("Generating plots...")
    plot_functions.plot_nationality_distribution(df, f"nationality_distribution_{date}")
    plot_functions.plot_country_of_residence(df, f"country_of_residence_{date}")
    plot_functions.plot_education_level(df, f"education_level_{date}")
    plot_functions.plot_salary_distribution(df, f"salary_distribution_{date}")

    output_dir = os.path.join("applicant_profiles", f"applicant_profiles_{date}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving {len(applicants)} applicant profiles to {output_dir}/...")
    width = len(str(len(applicants)))
    for i, applicant in enumerate(applicants, start=1):
        profile_path = os.path.join(output_dir, f"profile_{i:0{width}d}.json")
        with open(profile_path, "w", encoding="utf-8") as f:
            json.dump(applicant, f, indent=4, ensure_ascii=False)
    print("Done.")
