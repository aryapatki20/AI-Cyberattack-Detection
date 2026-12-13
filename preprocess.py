
import pandas as pd
import os

# Folders
DATASET_FOLDER = "dataset"
OUTPUT_FOLDER = "processed"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

output_file = os.path.join(OUTPUT_FOLDER, "binary_dataset.csv")

# Small sample limits for each CSV file
SAMPLE_PER_CLASS = 500
CHUNK_SIZE = 5000

# Remove old output if it exists
if os.path.exists(output_file):
    os.remove(output_file)

first_file = True

for filename in os.listdir(DATASET_FOLDER):

    if not filename.endswith(".csv"):
        continue

    print("\nProcessing:", filename)

    file_path = os.path.join(DATASET_FOLDER, filename)

    benign_count = 0
    attack_count = 0

    for chunk in pd.read_csv(file_path, chunksize=CHUNK_SIZE):

        # Clean column names and labels
        chunk.columns = chunk.columns.str.strip()
        chunk[" Label"] = chunk[" Label"].str.strip() if " Label" in chunk.columns else chunk["Label"].str.strip()

        label_column = "Label" if "Label" in chunk.columns else " Label"

        # Convert original labels into two classes
        chunk["Label"] = chunk[label_column].apply(
            lambda x: "BENIGN" if x == "BENIGN" else "ATTACK"
        )

        benign = chunk[chunk["Label"] == "BENIGN"]
        attack = chunk[chunk["Label"] == "ATTACK"]

        # Take only the remaining required samples
        benign = benign.sample(
            n=min(len(benign), SAMPLE_PER_CLASS - benign_count),
            random_state=42
        ) if benign_count < SAMPLE_PER_CLASS else benign.iloc[0:0]

        attack = attack.sample(
            n=min(len(attack), SAMPLE_PER_CLASS - attack_count),
            random_state=42
        ) if attack_count < SAMPLE_PER_CLASS else attack.iloc[0:0]

        selected = pd.concat([benign, attack])

        if not selected.empty:
            selected.to_csv(
                output_file,
                mode="w" if first_file else "a",
                header=first_file,
                index=False
            )
            first_file = False

            benign_count += len(benign)
            attack_count += len(attack)

        if benign_count >= SAMPLE_PER_CLASS and attack_count >= SAMPLE_PER_CLASS:
            break

    print("Benign samples:", benign_count)
    print("Attack samples:", attack_count)

print("\nPreprocessing completed!")
print("Output saved at:", output_file)
