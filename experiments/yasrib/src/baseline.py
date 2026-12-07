import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

df = pd.read_csv("data/FileList.csv")

train = df[df["Split"] == "TRAIN"]
mean_ef = train["EF"].mean()

results = []

for split in ["VAL", "TEST"]:
    subset = df[df["Split"] == split]
    actual = subset["EF"].to_numpy()
    predicted = np.full(len(subset), mean_ef)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    results.append({
        "Model": "Mean EF Baseline",
        "Split": split,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{split} Results:")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

pd.DataFrame(results).to_csv(
    "results/baseline_metrics.csv", index=False
)

print(f"\nTraining Mean EF: {mean_ef:.4f}")
print("Baseline results saved successfully.")
