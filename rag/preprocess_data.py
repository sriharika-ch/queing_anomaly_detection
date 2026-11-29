
import pandas as pd
from pathlib import Path

# 1. Locate the original dataset
PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "banking_queue_dataset.csv"

# 2. Load the original dataset
df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully.")
print("Original dataset shape:", df.shape)

# 3. Check timestamp type before conversion
print("\nBefore conversion:")
print(df["timestamp"].dtype)

# 4. Convert only timestamp in memory
df["timestamp"] = pd.to_datetime(df["timestamp"])

# 5. Check timestamp type after conversion
print("\nAfter conversion:")
print(df["timestamp"].dtype)

# 6. Display converted timestamps
print("\nConverted timestamps:")
print(df["timestamp"].head())

# 7. Create output directory
OUTPUT_DIR = PROJECT_DIR / "rag" / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 8. Save converted dataset separately
OUTPUT_FILE = OUTPUT_DIR / "timestamp_converted_dataset.csv"

df.to_csv(OUTPUT_FILE, index=False)

print("\nConverted dataset saved at:", OUTPUT_FILE)
print("Converted dataset shape:", df.shape)

print("\nTimestamp conversion completed.")
print("Original CSV remains unchanged.")
