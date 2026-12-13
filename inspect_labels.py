
import pandas as pd
import os

dataset_path = "dataset"

for file in os.listdir(dataset_path):

    if file.endswith(".csv"):

        print("\nFILE:", file)

        path = os.path.join(dataset_path, file)

        # Read only the column names first
        columns = pd.read_csv(path, nrows=0).columns
        label_column = next(
            col for col in columns if col.strip() == "Label"
        )

        # Read labels in smaller chunks to save memory
        label_counts = {}

        for chunk in pd.read_csv(
            path,
            usecols=[label_column],
            chunksize=100000
        ):
            labels = chunk[label_column].astype(str).str.strip()
            counts = labels.value_counts()

            for label, count in counts.items():
                label_counts[label] = (
                    label_counts.get(label, 0) + count
                )

        for label, count in sorted(label_counts.items()):
            print(label, ":", count)
