
import pandas as pd
from pathlib import Path

# 1. Locate project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_DIR = PROJECT_DIR / "rag" / "data" / "chunks"
OUTPUT_DIR = PROJECT_DIR / "rag" / "data" / "documents"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Get all CSV chunk files
chunk_files = sorted(CHUNKS_DIR.glob("chunk_*.csv"))

print("Total chunk files found:", len(chunk_files))

if not chunk_files:
    raise FileNotFoundError("No CSV chunk files found!")

# 3. Convert each CSV chunk into a text document
for chunk_file in chunk_files:

    # Read one chunk
    df = pd.read_csv(chunk_file)

    # Extract scenario information
    scenario = df["scenario"].iloc[0]

    start_time = df["timestamp"].iloc[0]
    end_time = df["timestamp"].iloc[-1]

    # Convert all rows and columns into readable text
    historical_records = df.to_string(
        index=False,
        max_rows=len(df),
        max_cols=len(df.columns),
        max_colwidth=None,
        line_width=None
    )

    document_text = f"""
QUEUING SYSTEM HISTORICAL DATA

Chunk ID: {chunk_file.stem}
Scenario: {scenario}

Time Period:
Start: {start_time}
End: {end_time}

Number of rows: {len(df)}
Number of columns: {len(df.columns)}

Column Names:
{", ".join(df.columns)}

Historical Records:

{historical_records}
"""

    # Save as a separate text document
    output_file = OUTPUT_DIR / f"{chunk_file.stem}.txt"

    output_file.write_text(document_text, encoding="utf-8")

    print(
        f"Created document: {output_file.name} "
        f"({len(df)} rows, {len(df.columns)} columns)"
    )

# 4. Final summary
print("\nDocument conversion completed successfully.")
print("Total documents created:", len(chunk_files))
print("Output directory:", OUTPUT_DIR)
