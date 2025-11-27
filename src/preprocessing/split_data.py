# Reads original dataset and splits into 3 versions for training purposes

# src/preprocessing/split_data.py
import pandas as pd
from sklearn.model_selection import train_test_split

def split_telco_data(input_path="data/telco_churn.csv", output_dir="data/"):
    """
    Splits the Telco Churn dataset into 3 parts (simulating time-based batches)
    and saves them as separate CSV files.
    """
    df = pd.read_csv(input_path)

    # First split: 1/3 for part1, 2/3 for rest
    part1, rest = train_test_split(
        df, test_size=2/3, random_state=42, stratify=df["Churn"]
    )

    # Second split: split rest into two equal halves
    part2, part3 = train_test_split(
        rest, test_size=0.5, random_state=42, stratify=rest["Churn"]
    )

    # Save parts
    part1.to_csv(f"{output_dir}telco_part1.csv", index=False)
    part2.to_csv(f"{output_dir}telco_part2.csv", index=False)
    part3.to_csv(f"{output_dir}telco_part3.csv", index=False)

    print("Splitting completed.")
    print("Part shapes:", part1.shape, part2.shape, part3.shape)
    print("Churn distribution per part:")
    print("Part1:", part1["Churn"].value_counts(normalize=True).to_dict())
    print("Part2:", part2["Churn"].value_counts(normalize=True).to_dict())
    print("Part3:", part3["Churn"].value_counts(normalize=True).to_dict())


if __name__ == "__main__":
    split_telco_data()
