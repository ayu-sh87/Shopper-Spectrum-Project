"""
preprocessing.py
----------------
Load and clean the online-retail dataset.

Cleaning rules (from the project brief):
  - Remove rows with missing CustomerID
  - Exclude cancelled invoices (InvoiceNo starting with 'C')
  - Remove negative or zero Quantity and UnitPrice
"""

import pandas as pd

# Default location of the dataset relative to the project root.
DATA_PATH = "data/online_retail.csv"


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Read the raw dataset into a DataFrame.

    Works with CSV by default. If you have an .xlsx file, swap the line below
    for: df = pd.read_excel(path)
    """
    df = pd.read_csv(path, encoding="ISO-8859-1")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning rules and return a tidy DataFrame."""
    df = df.copy()

    # Standardise column names just in case there are stray spaces.
    df.columns = [c.strip() for c in df.columns]

    # 1. Drop rows without a CustomerID — we can't segment anonymous buyers.
    df = df.dropna(subset=["CustomerID"])

    # 2. Remove cancelled invoices (InvoiceNo starts with 'C').
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df = df[~df["InvoiceNo"].str.startswith("C")]

    # 3. Keep only positive quantities and prices.
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    # Helpful derived columns.
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    # Remove exact duplicate rows.
    df = df.drop_duplicates()

    return df.reset_index(drop=True)


def get_clean_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Convenience: load + clean in one call."""
    return clean_data(load_data(path))


if __name__ == "__main__":
    data = get_clean_data()
    print(f"Clean dataset: {data.shape[0]:,} rows, {data.shape[1]} columns")
    print(data.head())
