
import pandas as pd
import os

dataset_path = "dataset"

files = [f for f in os.listdir(dataset_path) if f.endswith(".csv")]

print("TOTAL CSV FILES:", len(files))

for file in files:
    print("\nFILE:", file)

    df = pd.read_csv(
        os.path.join(dataset_path, file),
        nrows=5
    )

    print(df.head())
    print("TOTAL COLUMNS:", len(df.columns))
