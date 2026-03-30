import matplotlib.pyplot as plt
import seaborn
from datetime import datetime
import os


def plot_nationality_distribution(df, filename):
    os.makedirs("img/nationality_distribution", exist_ok=True)
    plt.figure(figsize=(14, 8))
    nationality_counts = df["nationality"].value_counts()
    seaborn.barplot(x=nationality_counts.values, y=nationality_counts.index)
    plt.title("Nationality Distribution", fontsize=16, fontweight="bold")
    plt.xlabel("Count", fontsize=12)
    plt.ylabel("Nationality", fontsize=12)
    plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    plt.tight_layout()
    plt.savefig(
        f"img/nationality_distribution/{filename}.png", dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_country_of_residence(df, filename):
    os.makedirs("img/country_of_residence", exist_ok=True)
    plt.figure(figsize=(10, 6))
    residence_counts = df["countryOfResidence"].value_counts()
    seaborn.barplot(x=residence_counts.values, y=residence_counts.index)
    plt.title("Country of Residence Distribution", fontsize=16, fontweight="bold")
    plt.xlabel("Count", fontsize=12)
    plt.ylabel("Country of Residence", fontsize=12)
    plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    plt.tight_layout()
    plt.savefig(
        f"img/country_of_residence/{filename}.png", dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_education_level(df, filename):
    os.makedirs("img/highest_education", exist_ok=True)
    plt.figure(figsize=(12, 6))
    education_counts = df["highestEducation"].value_counts()
    seaborn.barplot(x=education_counts.values, y=education_counts.index)
    plt.title("Highest Education Level Distribution", fontsize=16, fontweight="bold")
    plt.xlabel("Count", fontsize=12)
    plt.ylabel("Highest Education Level", fontsize=12)
    plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    plt.tight_layout()
    plt.savefig(f"img/highest_education/{filename}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_salary_distribution(df, filename):
    os.makedirs("img/salary_distribution", exist_ok=True)
    plt.figure(figsize=(10, 6))
    seaborn.histplot(data=df, x="proposedSalary", bins=20, kde=True)
    plt.title("Proposed Salary Distribution", fontsize=16, fontweight="bold")
    plt.xlabel("Salary (€)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"img/salary_distribution/{filename}.png", dpi=300, bbox_inches="tight")
    plt.close()
