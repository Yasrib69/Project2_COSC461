import argparse
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def explore_dataset(root_dir):

    root_dir = Path(root_dir)
    output_dir = Path("results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset information
    df = pd.read_csv(root_dir / "FileList.csv")

    # Dataset overview
    print("\nDataset Overview")
    print("----------------")
    print("Total samples:", len(df))
    print("\nDataset columns:")
    print(df.columns.tolist())

    # Dataset splits
    print("\nDataset Splits:")
    print(df["Split"].value_counts())

    # Ejection fraction statistics
    print("\nEjection Fraction Statistics:")
    print(df["EF"].describe())

    # Check missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # EF distribution
    plt.figure(figsize=(8, 5))
    plt.hist(df["EF"], bins=30, edgecolor="black")
    plt.xlabel("Ejection Fraction (%)")
    plt.ylabel("Number of Samples")
    plt.title("Ejection Fraction Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "ef_distribution.png")
    plt.close()

    # Dataset split distribution
    plt.figure(figsize=(8, 5))
    df["Split"].value_counts().plot(kind="bar")
    plt.xlabel("Dataset Split")
    plt.ylabel("Number of Samples")
    plt.title("Dataset Split Distribution")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_dir / "dataset_splits.png")
    plt.close()

    # EF distribution across dataset splits
    plt.figure(figsize=(8, 5))
    df.boxplot(column="EF", by="Split")
    plt.title("EF Distribution Across Dataset Splits")
    plt.suptitle("")
    plt.xlabel("Dataset Split")
    plt.ylabel("Ejection Fraction (%)")
    plt.tight_layout()
    plt.savefig(output_dir / "ef_by_split.png")
    plt.close("all")

    print("\nAll figures saved to:", output_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    explore_dataset(args.data_dir)
