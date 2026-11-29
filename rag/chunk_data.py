
import pandas as pd
from pathlib import Path

# 1. Locate the converted dataset
PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "rag" / "data" / "timestamp_converted_dataset.csv"

# 2. Load the dataset
df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)

# 3. Chunking configuration
CHUNK_SIZE = 100
OVERLAP = 20
STRIDE = CHUNK_SIZE - OVERLAP

# 4. Create output directory
OUTPUT_DIR = PROJECT_DIR / "rag" / "data" / "chunks"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 5. Remove old chunk files
for old_file in OUTPUT_DIR.glob("chunk_*.csv"):
    old_file.unlink()

# 6. Identify separate continuous scenario runs
run_ids = df["scenario"].ne(df["scenario"].shift()).cumsum()

chunk_number = 1
covered_rows = set()

# 7. Generate chunks within each scenario run
for run_id, scenario_data in df.groupby(run_ids, sort=False):

    # Preserve original DataFrame indices
    scenario_name = scenario_data["scenario"].iloc[0]

    scenario_length = len(scenario_data)

    # Generate standard overlapping chunks
    starts = list(
        range(0, scenario_length - CHUNK_SIZE + 1, STRIDE)
    )

    # 8. Add a final chunk aligned with the end
    final_start = scenario_length - CHUNK_SIZE

    if starts[-1] != final_start:
        starts.append(final_start)

    # 9. Save all chunks
    for start in starts:

        end = start + CHUNK_SIZE

        chunk = scenario_data.iloc[start:end].copy()

        output_file = OUTPUT_DIR / (
            f"chunk_{chunk_number:04d}_{scenario_name}.csv"
        )

        chunk.to_csv(output_file, index=False)

        # Track original dataset row indices
        covered_rows.update(scenario_data.index[start:end])

        print(
            f"Created chunk {chunk_number}: "
            f"{scenario_name}, "
            f"{len(chunk)} rows"
        )

        chunk_number += 1

# 10. Verify complete row coverage
uncovered_rows = set(df.index) - covered_rows

print("\nCoverage verification:")
print("Original rows:", len(df))
print("Covered rows:", len(covered_rows))
print("Uncovered rows:", len(uncovered_rows))

if uncovered_rows:
    print("WARNING: Some rows are not covered.")
else:
    print("SUCCESS: Every original row is covered.")

# 11. Final summary
print("\nChunking completed successfully.")
print("Total chunks created:", chunk_number - 1)
print("Chunk size:", CHUNK_SIZE)
print("Standard stride:", STRIDE)
print("Standard overlap:", OVERLAP)
print("Output folder:", OUTPUT_DIR)
