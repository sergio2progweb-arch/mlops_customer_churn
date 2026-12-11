
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# CONFIGURACIÓN
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


# --------------------------------------------------
# CARGA DE DATOS
# --------------------------------------------------

def load_data(path: Path) -> pd.DataFrame:
    """Carga el dataset original."""
    return pd.read_csv(path)


# --------------------------------------------------
# ANÁLISIS EXPLORATORIO
# --------------------------------------------------

def main():

    df = load_data(DATA_PATH)

    print("\n========== DIMENSIONES ==========")
    print(df.shape)

    print("\n========== PRIMERAS FILAS ==========")
    print(df.head())

    print("\n========== TIPOS DE DATOS ==========")
    print(df.dtypes)

    print("\n========== VALORES NULOS ==========")
    print(df.isnull().sum())

    print("\n========== VALORES ÚNICOS ==========")
    print(df.nunique())

    print("\n========== DISTRIBUCIÓN CHURN ==========")
    print(df["Churn"].value_counts())

    print("\n========== PORCENTAJES CHURN ==========")
    print(df["Churn"].value_counts(normalize=True) * 100)

    print("\n========== DUPLICADOS ==========")
    print(df.duplicated().sum())

    print("\n========== TOTALCHARGES ==========")
    print("Tipo:", df["TotalCharges"].dtype)
    print("Espacios en blanco:", (df["TotalCharges"].str.strip() == "").sum())


if __name__ == "__main__":
    main()
