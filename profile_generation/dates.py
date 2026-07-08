"""Date helpers: random sampling and low-level parsing/formatting utilities."""

import random
from datetime import datetime

import pandas as pd

DATE_FMT = "%Y-%m-%d"


def parse_date(value):
    return datetime.strptime(value, DATE_FMT) if value else None


def fmt_date(dt):
    return dt.strftime(DATE_FMT)


def add_months(dt, months):
    return dt + pd.Timedelta(days=int(months * 30.44))


def random_birth_date():
    year = random.randint(1956, 2008)
    month = random.randint(1, 12)
    if month == 2:
        day = random.randint(1, 28)
    elif month in [4, 6, 9, 11]:
        day = random.randint(1, 30)
    else:
        day = random.randint(1, 31)
    return f"{year}-{month:02d}-{day:02d}"


def random_date_from_today(max_years_in_future=10):
    today = datetime.now()
    year = random.randint(today.year, today.year + max_years_in_future)
    month = random.randint(1, 12)
    if month == 2:
        day = random.randint(1, 28)
    elif month in [4, 6, 9, 11]:
        day = random.randint(1, 30)
    else:
        day = random.randint(1, 31)
    return f"{year}-{month:02d}-{day:02d}"


def random_date_between_months(min_months, max_months):
    today = datetime.now()
    min_days = int(min_months * 30.44)
    max_days = int(max_months * 30.44)
    delta_days = random.randint(min_days, max_days)
    future_date = today + pd.Timedelta(days=delta_days)
    return future_date.strftime(DATE_FMT)


def get_age(date_of_birth):
    birth = datetime.strptime(date_of_birth, DATE_FMT)
    today = datetime.now()
    return (
        today.year
        - birth.year
        - ((today.month, today.day) < (birth.month, birth.day))
    )
