"""
Synthetic Dataset Generator for Auto-Audit-Engine.
Generates realistic messy and collinear benchmark datasets for verification:
1. messy_churn.csv (Classification: Missingness, extreme outliers, duplicates, class imbalance)
2. housing_collinear.csv (Regression: Severe multicollinearity, VIF > 10, high skewness)
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_messy_churn(output_path: Path, n_rows: int = 250, seed: int = 42):
    np.random.seed(seed)
    
    customer_ids = [f"CUST-{1000 + i}" for i in range(n_rows)]
    ages = np.random.normal(loc=41, scale=12, size=n_rows).round()
    tenure_months = np.random.randint(1, 72, size=n_rows)
    monthly_charges = np.random.uniform(20.0, 115.0, size=n_rows).round(2)
    contracts = np.random.choice(["Month-to-month", "One year", "Two year"], size=n_rows, p=[0.55, 0.25, 0.20])
    payment_methods = np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], size=n_rows)
    signup_dates = pd.date_range(start="2020-01-01", periods=n_rows, freq="3D").strftime("%Y-%m-%d").tolist()
    
    # Target: Churn with class imbalance (~82:18)
    churn = np.random.choice([0, 1], size=n_rows, p=[0.82, 0.18])
    
    df = pd.DataFrame({
        "customer_id": customer_ids,
        "age": ages,
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "contract_type": contracts,
        "payment_method": payment_methods,
        "signup_date": signup_dates,
        "churn": churn
    })
    
    # Inject intentional anomalies
    outlier_idx_age = [5, 18, 42, 88, 120]
    for idx, val in zip(outlier_idx_age, [185.0, 240.0, -15.0, 310.0, 195.0]):
        df.at[idx, "age"] = val
        
    outlier_idx_charges = [12, 65, 110]
    for idx, val in zip(outlier_idx_charges, [5800.0, 9200.0, 7500.0]):
        df.at[idx, "monthly_charges"] = val

    null_idx_charges = [3, 14, 27, 50, 71, 99, 140, 180]
    df.loc[null_idx_charges, "monthly_charges"] = np.nan
    
    null_idx_contract = [10, 22, 45, 80, 115]
    df.loc[null_idx_contract, "contract_type"] = np.nan
    
    junk_col = [np.nan if np.random.rand() < 0.70 else "legacy_survey_note" for _ in range(n_rows)]
    df["junk_survey_notes"] = junk_col
    
    duplicates = df.iloc[[1, 7, 20]].copy()
    df = pd.concat([df, duplicates], ignore_index=True)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated messy dataset at {output_path} (Shape: {df.shape})")


def generate_housing_collinear(output_path: Path, n_rows: int = 300, seed: int = 101):
    np.random.seed(seed)
    
    # Base features
    sq_ft = np.random.lognormal(mean=7.5, sigma=0.6, size=n_rows)  # Heavily skewed
    bedrooms = np.random.choice([1, 2, 3, 4, 5], size=n_rows, p=[0.1, 0.3, 0.35, 0.2, 0.05])
    
    # Highly collinear features (r > 0.90 with sq_ft and each other)
    living_area_sqft = sq_ft * 0.85 + np.random.normal(0, 15, size=n_rows)
    total_rooms = bedrooms + (sq_ft / 350.0).round() + np.random.normal(0, 0.3, size=n_rows)
    
    # Lot size with right skew
    lot_size_acres = np.random.exponential(scale=0.8, size=n_rows) + 0.1
    property_tax = sq_ft * 1.8 + np.random.normal(0, 200, size=n_rows)
    
    # Target: House Price (Continuous regression target with right skew)
    price = 150000 + (sq_ft * 180.0) + (bedrooms * 15000) + (lot_size_acres * 25000) + np.random.normal(0, 25000, size=n_rows)
    
    df = pd.DataFrame({
        "property_id": [f"PROP-{2000 + i}" for i in range(n_rows)],
        "sq_ft": sq_ft.round(1),
        "living_area_sqft": living_area_sqft.round(1),
        "bedrooms": bedrooms,
        "total_rooms": total_rooms.round(1),
        "lot_size_acres": lot_size_acres.round(2),
        "property_tax_annual": property_tax.round(2),
        "price": price.round(2)
    })
    
    # Inject missing values
    df.loc[np.random.choice(n_rows, 12, replace=False), "lot_size_acres"] = np.nan
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated collinear housing dataset at {output_path} (Shape: {df.shape})")


if __name__ == "__main__":
    folder = Path(__file__).parent
    generate_messy_churn(folder / "messy_churn.csv")
    generate_housing_collinear(folder / "housing_collinear.csv")
