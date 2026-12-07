from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/FileList.csv")
Path("figures").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# 1. Ejection fraction distribution
plt.figure(figsize=(8, 5))
plt.hist(df["EF"], bins=30, edgecolor="black")
plt.xlabel("Ejection Fraction (%)")
plt.ylabel("Number of Videos")
plt.title("Ejection Fraction Distribution")
plt.tight_layout()
plt.savefig("figures/ef_distribution.png", dpi=300)
plt.close()

# 2. Dataset split distribution
plt.figure(figsize=(7, 5))
df["Split"].value_counts().reindex(
    ["TRAIN", "VAL", "TEST"]
).plot(kind="bar", rot=0)
plt.xlabel("Dataset Split")
plt.ylabel("Number of Videos")
plt.title("Dataset Split Distribution")
plt.tight_layout()
plt.savefig("figures/dataset_split.png", dpi=300)
plt.close()

# 3. Number of frames
plt.figure(figsize=(8, 5))
plt.hist(df["NumberOfFrames"], bins=40, edgecolor="black")
plt.xlabel("Number of Frames")
plt.ylabel("Number of Videos")
plt.title("Video Frame Count Distribution")
plt.tight_layout()
plt.savefig("figures/frame_distribution.png", dpi=300)
plt.close()

# 4. EF distribution across splits
plt.figure(figsize=(8, 5))
df.boxplot(column="EF", by="Split")
plt.title("EF Distribution Across Dataset Splits")
plt.suptitle("")
plt.xlabel("Dataset Split")
plt.ylabel("Ejection Fraction (%)")
plt.tight_layout()
plt.savefig("figures/ef_by_split.png", dpi=300)
plt.close()

# 5. Frame rate distribution
plt.figure(figsize=(8, 5))
plt.hist(df["FPS"], bins=30, edgecolor="black")
plt.xlabel("Frames Per Second")
plt.ylabel("Number of Videos")
plt.title("Video Frame Rate Distribution")
plt.tight_layout()
plt.savefig("figures/fps_distribution.png", dpi=300)
plt.close()

# Save statistical summaries
df.describe().to_csv("results/dataset_statistics.csv")
df.groupby("Split")["EF"].describe().to_csv(
    "results/ef_split_statistics.csv"
)

print("EDA completed successfully.")
print("Five figures saved in figures/")
print("Statistical summaries saved in results/")
