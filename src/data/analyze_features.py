
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


def main():

    df = pd.read_csv(DATA_PATH)

    # Convertimos TotalCharges para poder analizarlo
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].str.strip(),
        errors="coerce"
    )

    print("\n========== ESTADÍSTICAS NUMÉRICAS ==========")
    print(
        df[
            ["SeniorCitizen", "tenure",
             "MonthlyCharges", "TotalCharges"]
        ].describe().round(2)
    )

    print("\n========== ABANDONO SEGÚN CONTRATO ==========")

    print(
        pd.crosstab(
            df["Contract"],
            df["Churn"],
            normalize="index"
        ).mul(100).round(2)
    )

    print("\n========== ABANDONO SEGÚN MÉTODO DE PAGO ==========")

    print(
        pd.crosstab(
            df["PaymentMethod"],
            df["Churn"],
            normalize="index"
        ).mul(100).round(2)
    )

    print("\n========== ABANDONO SEGÚN SERVICIO DE INTERNET ==========")

    print(
        pd.crosstab(
            df["InternetService"],
            df["Churn"],
            normalize="index"
        ).mul(100).round(2)
    )

    print("\n========== ANTIGÜEDAD SEGÚN CHURN ==========")

    print(
        df.groupby("Churn", observed=True)["tenure"]
        .agg(["mean", "median", "min", "max"])
        .round(2)
    )

    print("\n========== CUOTA MENSUAL SEGÚN CHURN ==========")

    print(
        df.groupby("Churn", observed=True)["MonthlyCharges"]
        .agg(["mean", "median", "min", "max"])
        .round(2)
    )


if __name__ == "__main__":
    main()
