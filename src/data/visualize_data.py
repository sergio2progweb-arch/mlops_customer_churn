
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA_PATH)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].str.strip(),
    errors="coerce"
)

# 1. Distribución de Churn
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Distribución de abandono de clientes")
plt.savefig(OUTPUT_PATH / "churn_distribution.png", dpi=150)
plt.close()

# 2. Abandono según contrato
plt.figure(figsize=(8, 5))
sns.barplot(
    data=df,
    x="Contract",
    y=df["Churn"].eq("Yes").astype(int),
    errorbar=None
)
plt.ylabel("Tasa de abandono")
plt.title("Abandono según tipo de contrato")
plt.savefig(OUTPUT_PATH / "churn_by_contract.png", dpi=150)
plt.close()

# 3. Antigüedad según Churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Antigüedad según abandono")
plt.savefig(OUTPUT_PATH / "tenure_by_churn.png", dpi=150)
plt.close()

# 4. Cuota mensual según Churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Cuota mensual según abandono")
plt.savefig(OUTPUT_PATH / "monthly_charges_by_churn.png", dpi=150)
plt.close()

# 5. Abandono según método de pago
plt.figure(figsize=(10, 5))
sns.barplot(
    data=df,
    x="PaymentMethod",
    y=df["Churn"].eq("Yes").astype(int),
    errorbar=None
)
plt.xticks(rotation=20, ha="right")
plt.ylabel("Tasa de abandono")
plt.title("Abandono según método de pago")
plt.tight_layout()
plt.savefig(OUTPUT_PATH / "churn_by_payment.png", dpi=150)
plt.close()

print("Gráficas generadas correctamente:")
for path in OUTPUT_PATH.glob("*.png"):
    print(path)
