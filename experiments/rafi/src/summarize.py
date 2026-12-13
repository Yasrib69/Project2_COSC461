"""Collect every experiments/*/metrics.json into results/ (table + plots) for the report."""
import glob, json, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/tables", exist_ok=True)
rows = [json.load(open(f)) for f in sorted(glob.glob("experiments/*/metrics.json"))]
if not rows:
    raise SystemExit("No finished runs found in experiments/")
df = pd.DataFrame(rows).sort_values(["model", "pretrained", "frames"])
cols = ["run", "model", "frames", "pretrained", "epochs", "test_mae", "test_rmse", "test_r2"]
df[cols].round(3).to_csv("results/tables/summary.csv", index=False)
print(df[cols].round(3).to_string(index=False))

fc = df[(df.model == "r2plus1d_18") & (df.pretrained)].sort_values("frames")
if len(fc) > 1:
    plt.figure(figsize=(4.5, 3.2)); plt.plot(fc.frames, fc.test_mae, "o-")
    plt.xlabel("Input frames"); plt.ylabel("Test MAE (EF %)"); plt.title("Effect of frame count")
    plt.tight_layout(); plt.savefig("results/figures/frame_count.png", dpi=200); plt.close()

plt.figure(figsize=(6, 3.5)); plt.barh(df.run, df.test_mae)
plt.xlabel("Test MAE (EF %)"); plt.tight_layout(); plt.savefig("results/figures/all_runs_mae.png", dpi=200); plt.close()

for r in df.run:
    d = f"experiments/{r}"
    log = pd.read_csv(f"{d}/log.csv")
    plt.figure(figsize=(4.5, 3.2)); plt.plot(log.epoch, log.train_mae, label="train"); plt.plot(log.epoch, log.val_mae, label="val")
    plt.xlabel("Epoch"); plt.ylabel("MAE"); plt.title(r); plt.legend(); plt.tight_layout()
    plt.savefig(f"results/figures/{r}_curve.png", dpi=200); plt.close()
    p = pd.read_csv(f"{d}/test_predictions.csv")
    plt.figure(figsize=(3.6, 3.6)); plt.scatter(p.ef_true, p.ef_pred, s=4, alpha=0.4); plt.plot([5, 90], [5, 90], "k--", lw=1)
    plt.xlabel("True EF"); plt.ylabel("Predicted EF"); plt.title(r); plt.tight_layout()
    plt.savefig(f"results/figures/{r}_scatter.png", dpi=200); plt.close()
print("Saved results/tables/summary.csv and results/figures/*.png")
