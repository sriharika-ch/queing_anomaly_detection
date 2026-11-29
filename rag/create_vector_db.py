
import chromadb
import pandas as pd
from pathlib import Path

# 1. Define project folders
PROJECT_DIR = Path(__file__).resolve().parent

CHUNKS_DIR = PROJECT_DIR / "data" / "chunks"
SUMMARIES_DIR = PROJECT_DIR / "data" / "summaries"
CHROMA_DB_DIR = PROJECT_DIR / "chroma_db"

SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)

# 2. Connect to persistent ChromaDB
client = chromadb.PersistentClient(
    path=str(CHROMA_DB_DIR)
)

# 3. Find CSV chunks
chunk_files = sorted(CHUNKS_DIR.glob("chunk_*.csv"))

print("Total CSV chunks found:", len(chunk_files))

if not chunk_files:
    raise FileNotFoundError("No CSV chunks found!")

# 4. Prepare summaries, IDs and metadata
documents = []
ids = []
metadatas = []


def get_stats(df, column):

    if column not in df.columns:
        return "not available"

    values = pd.to_numeric(
        df[column], errors="coerce"
    ).dropna()

    if values.empty:
        return "not available"

    return (
        f"minimum={values.min():.2f}, "
        f"maximum={values.max():.2f}, "
        f"average={values.mean():.2f}"
    )


# 5. Generate summaries from all current chunks
for file_path in chunk_files:

    df = pd.read_csv(file_path)

    chunk_id = file_path.stem

    scenario = str(df["scenario"].iloc[0])
    start_time = str(df["timestamp"].iloc[0])
    end_time = str(df["timestamp"].iloc[-1])

    queue_stats = get_stats(df, "queue_length")
    occupancy_stats = get_stats(df, "system_occupancy")
    waiting_stats = get_stats(df, "average_waiting_time")
    utilization_stats = get_stats(df, "server_utilization")

    max_waiting = get_stats(df, "maximum_waiting_time")
    arrival_stats = get_stats(df, "arrivals_this_second")
    service_stats = get_stats(df, "served_this_second")

    dropped_total = pd.to_numeric(
        df["dropped_this_second"], errors="coerce"
    ).sum()

    abandoned_total = pd.to_numeric(
        df["abandoned_this_second"], errors="coerce"
    ).sum()

    capacity_values = df["queue_capacity"].unique()

    summary = f"""
Queuing system historical scenario: {scenario}.

Scenario type: {scenario}.
Chunk ID: {chunk_id}.
Time period: {start_time} to {end_time}.
Number of historical records: {len(df)}.

Queue conditions:
Queue length: {queue_stats}.
System occupancy: {occupancy_stats}.
Queue capacity values: {list(capacity_values)}.

Arrival and service conditions:
Arrivals per second: {arrival_stats}.
Customers served per second: {service_stats}.
Total customers dropped in this chunk: {dropped_total}.

Waiting and performance conditions:
Average waiting time: {waiting_stats}.
Maximum waiting time metric: {max_waiting}.
Server utilization: {utilization_stats}.
Total abandoned customers: {abandoned_total}.

Use this historical chunk as evidence when answering questions
about {scenario}, queue buildup, customer arrivals, service
performance, waiting times, dropped customers and system behavior.
"""

    summary_file = SUMMARIES_DIR / f"{chunk_id}.txt"

    summary_file.write_text(
        summary.strip(), encoding="utf-8"
    )

    documents.append(summary)
    ids.append(chunk_id)

    metadatas.append({
        "filename": file_path.name,
        "scenario": scenario,
        "start_time": start_time,
        "end_time": end_time
    })


# 6. Remove obsolete summary files
current_ids = set(ids)

for old_file in SUMMARIES_DIR.glob("chunk_*.txt"):

    if old_file.stem not in current_ids:
        old_file.unlink()


# 7. Rebuild the ChromaDB collection
try:
    client.delete_collection(
        name="queue_anomaly_documents"
    )
except Exception:
    pass

collection = client.create_collection(
    name="queue_anomaly_documents"
)

# 8. Store the new summaries and generate embeddings
collection.upsert(
    ids=ids,
    documents=documents,
    metadatas=metadatas
)

# 9. Verify everything
print("\nVector database rebuilt successfully!")
print("Summaries created:", len(documents))
print("Summary files remaining:", len(
    list(SUMMARIES_DIR.glob("chunk_*.txt"))
))
print("Documents stored:", collection.count())
print("Summary folder:", SUMMARIES_DIR)
print("Database location:", CHROMA_DB_DIR)
