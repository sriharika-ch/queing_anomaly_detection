
import chromadb
import pandas as pd
from pathlib import Path


# 1. Locate project directories
PROJECT_DIR = Path(__file__).resolve().parent

CHROMA_DB_DIR = PROJECT_DIR / "chroma_db"
CHUNKS_DIR = PROJECT_DIR / "data" / "chunks"


# 2. Connect to ChromaDB
client = chromadb.PersistentClient(
    path=str(CHROMA_DB_DIR)
)

collection = client.get_collection(
    name="queue_anomaly_documents"
)


# 3. Identify scenarios from the user's question
SCENARIO_KEYWORDS = {
    "ARRIVAL_SURGE": [
        "arrival surge",
        "surge in arrivals"
    ],

    "SERVICE_SLOWDOWN": [
        "service slowdown",
        "slow service"
    ],

    "LONG_SERVICE_BLOCKAGE": [
        "long service blockage",
        "service blockage"
    ],

    "BUFFER_OVERFLOW": [
        "buffer overflow",
        "queue overflow"
    ],

    "CUSTOMER_ABANDONMENT": [
        "customer abandonment",
        "abandoned customers",
        "customer abandon"
    ],

    "SYSTEM_RECOVERY": [
    "system recovery",
    "system recover",
    "how does the system recover",
    "how does system recover",
    "how did the system recover",
    "during system recovery",
    "recovery phase",
    "recover after"
],

    "NORMAL": [
        "normal scenario",
        "normal operation"
    ]
}


def identify_scenario(query):

    query = query.lower()

    for scenario, keywords in SCENARIO_KEYWORDS.items():

        for keyword in keywords:

            if keyword in query:
                return scenario

    return None


# 4. Identify questions that need comparison across scenarios
def is_comparison_question(query):

    query = query.lower()

    comparison_phrases = [
        "which scenario",
        "across scenarios",
        "compare scenarios",
        "compare all scenarios",
        "among all scenarios",
        "between scenarios",
        "which has the highest",
        "which has the lowest"
    ]

    return any(
        phrase in query for phrase in comparison_phrases
    )


# 5. Load all chunks belonging to a scenario
def load_scenario_data(scenario):

    results = collection.get(
        where={"scenario": scenario},
        include=["documents", "metadatas"]
    )

    chunk_ids = results["ids"]

    if not chunk_ids:
        return None, []

    dataframes = []

    for chunk_id in chunk_ids:

        csv_file = CHUNKS_DIR / f"{chunk_id}.csv"

        if csv_file.exists():

            df = pd.read_csv(csv_file)
            dataframes.append(df)

    if not dataframes:
        return None, chunk_ids

    # Combine all chunks belonging to the scenario
    combined_df = pd.concat(
        dataframes,
        ignore_index=True
    )

    # Remove overlapping records using timestamp
    combined_df = combined_df.drop_duplicates(
        subset=["timestamp"],
        keep="first"
    )

    return combined_df, chunk_ids


# 6. Calculate numerical evidence
def get_stats(df, column):

    if column not in df.columns:
        return "Not available"

    values = pd.to_numeric(
        df[column],
        errors="coerce"
    ).dropna()

    if values.empty:
        return "Not available"

    return (
        f"Minimum: {values.min():.2f}, "
        f"Maximum: {values.max():.2f}, "
        f"Average: {values.mean():.2f}"
    )


# 7. Generate evidence for one complete scenario
def generate_scenario_evidence(scenario):

    df, chunk_ids = load_scenario_data(scenario)

    if df is None:
        return f"No data available for {scenario}."

    evidence = f"""
SCENARIO: {scenario}

Retrieved chunks: {chunk_ids}

Records after removing overlapping timestamps: {len(df)}

Queue length:
{get_stats(df, "queue_length")}

System occupancy:
{get_stats(df, "system_occupancy")}

Average waiting time:
{get_stats(df, "average_waiting_time")}

Maximum waiting time:
{get_stats(df, "maximum_waiting_time")}

Highest observed waiting time:
{pd.to_numeric(df["maximum_waiting_time"], errors="coerce").max():.2f}

Server utilization:
{get_stats(df, "server_utilization")}

Total arrivals:
{pd.to_numeric(df["arrivals_this_second"], errors="coerce").sum()}

Total served:
{pd.to_numeric(df["served_this_second"], errors="coerce").sum()}

Total dropped:
{pd.to_numeric(df["dropped_this_second"], errors="coerce").sum()}

Total abandoned:
{pd.to_numeric(df["abandoned_this_second"], errors="coerce").sum()}
"""

    return evidence


# 8. Compare all scenarios
def compare_all_scenarios():

    all_records = collection.get(
        include=["metadatas"]
    )

    scenarios = sorted(set(
        metadata["scenario"]
        for metadata in all_records["metadatas"]
        if metadata and "scenario" in metadata
    ))

    comparison_results = []

    for scenario in scenarios:

        df, chunk_ids = load_scenario_data(scenario)

        if df is None:
            continue

        max_wait = pd.to_numeric(
            df["maximum_waiting_time"],
            errors="coerce"
        ).max()

        mean_interval_wait = pd.to_numeric(
            df["average_waiting_time"],
            errors="coerce"
        ).mean()

        comparison_results.append({
            "scenario": scenario,
            "highest_waiting_time": max_wait,
            "mean_of_recorded_interval_averages": mean_interval_wait,
            "records": len(df)
        })

    if not comparison_results:
        return "No scenario data is available for comparison."

    # Sort scenarios from highest to lowest observed waiting time
    comparison_results.sort(
        key=lambda item: item["highest_waiting_time"],
        reverse=True
    )

    # Identify the highest waiting time
    highest_wait = comparison_results[0]["highest_waiting_time"]

    top_scenarios = [
        item["scenario"]
        for item in comparison_results
        if item["highest_waiting_time"] == highest_wait
    ]

    evidence = [
        "COMPARISON OF ALL SCENARIOS",
        "",
        "IMPORTANT:",
        "- Waiting times are measured in seconds.",
        "- Highest waiting time means the maximum recorded waiting time.",
        "- The mean interval average is the mean of recorded per-second averages, not a customer-level average.",
        "- Records means the number of unique timestamps, not the number of customers.",
        "",
        f"SCENARIOS WITH THE HIGHEST WAITING TIME: {', '.join(top_scenarios)}",
        f"HIGHEST OBSERVED WAITING TIME: {highest_wait:.2f} seconds",
        "",
        "COMPLETE SCENARIO RANKING:"
    ]

    for rank, item in enumerate(comparison_results, start=1):

        evidence.append(
            f"{rank}. Scenario: {item['scenario']}; "
            f"Highest waiting time: {item['highest_waiting_time']:.2f} seconds; "
            f"Mean of recorded interval averages: "
            f"{item['mean_of_recorded_interval_averages']:.2f} seconds; "
            f"Unique records: {item['records']}."
        )

    return "\n".join(evidence)

# 9. Main retrieval function
def retrieve_evidence(query):

    scenario = identify_scenario(query)

    # First: Handle cross-scenario comparison questions
    if is_comparison_question(query):

        return (
            "WAITING TIME COMPARISON ACROSS ALL SCENARIOS\n\n"
            + compare_all_scenarios()
        )

    # Second: Handle individual scenario questions
    if scenario:

        return generate_scenario_evidence(scenario)

    # Third: General questions use semantic top-3 retrieval
    result_count = min(3, collection.count())

    if result_count == 0:
        return "No historical documents are available."

    results = collection.query(
        query_texts=[query],
        n_results=result_count
    )

    evidence = []

    for i, chunk_id in enumerate(results["ids"][0]):

        summary = results["documents"][0][i]
        distance = results["distances"][0][i]

        evidence.append(f"""
CHUNK: {chunk_id}
DISTANCE: {distance}

HISTORICAL SUMMARY:
{summary}
""")

    return "\n".join(evidence)


# 10. Standalone testing
if __name__ == "__main__":

    print("Connected to ChromaDB!")
    print("Total documents:", collection.count())

    query = input("\nEnter your question: ").strip()

    if query:

        retrieved_context = retrieve_evidence(query)

        print("\n========== RETRIEVED EVIDENCE ==========")
        print(retrieved_context)

    else:
        print("Please enter a valid question.")
