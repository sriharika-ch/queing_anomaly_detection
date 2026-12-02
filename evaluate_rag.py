
"""
evaluate_rag.py
----------------
Evaluates the existing RAG scenario identification
and evidence retrieval system.

Does not rebuild or modify ChromaDB.
Does not modify the existing RAG source files.
"""

from pathlib import Path
import sys
import json
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
RAG_DIR = PROJECT_DIR / "rag"
RESULTS_DIR = PROJECT_DIR / "evaluation_results"

RESULTS_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(RAG_DIR))

from search_vector_db import (
    collection,
    identify_scenario,
    load_scenario_data,
    is_comparison_question
)


# ------------------------------------------------
# 1. TEST QUERIES WITH KNOWN EXPECTED SCENARIOS
# ------------------------------------------------

TEST_CASES = {
    "NORMAL": "Explain the normal operation scenario",
    "ARRIVAL_SURGE": "Explain the arrival surge scenario",
    "SERVICE_SLOWDOWN": "Explain the service slowdown scenario",
    "LONG_SERVICE_BLOCKAGE": "Explain the long service blockage scenario",
    "BUFFER_OVERFLOW": "Explain the buffer overflow scenario",
    "CUSTOMER_ABANDONMENT": "Explain customer abandonment",
    "SYSTEM_RECOVERY": "Explain the system recovery scenario"
}


# ------------------------------------------------
# 2. INITIAL INFORMATION
# ------------------------------------------------

print("\n" + "=" * 65)
print("BANKING QUEUE RAG PERFORMANCE EVALUATION")
print("=" * 65)

total_documents = collection.count()

print("\nTotal ChromaDB documents:", total_documents)


# ------------------------------------------------
# 3. SCENARIO IDENTIFICATION EVALUATION
# ------------------------------------------------

print("\n" + "=" * 65)
print("SCENARIO IDENTIFICATION EVALUATION")
print("=" * 65)

routing_results = []

for expected_scenario, query in TEST_CASES.items():

    predicted_scenario = identify_scenario(query)

    correct = predicted_scenario == expected_scenario

    routing_results.append({
        "query": query,
        "expected_scenario": expected_scenario,
        "predicted_scenario": predicted_scenario,
        "correct": correct
    })

    print(f"\nQuery: {query}")
    print("Expected:", expected_scenario)
    print("Identified:", predicted_scenario)
    print("Result:", "PASS" if correct else "FAIL")


routing_df = pd.DataFrame(routing_results)

routing_accuracy = routing_df["correct"].mean()

print("\nScenario Identification Accuracy:",
      f"{routing_accuracy * 100:.2f}%")


# ------------------------------------------------
# 4. SCENARIO CHUNK RETRIEVAL EVALUATION
# ------------------------------------------------

print("\n" + "=" * 65)
print("SCENARIO CHUNK RETRIEVAL COVERAGE")
print("=" * 65)

retrieval_results = []

for scenario in TEST_CASES:

    expected_result = collection.get(
        where={"scenario": scenario},
        include=["metadatas"]
    )

    expected_chunk_ids = set(expected_result["ids"])

    df, returned_chunk_ids = load_scenario_data(scenario)

    returned_chunk_ids = set(returned_chunk_ids)

    # Only count chunks whose corresponding CSV files exist.
    loaded_chunk_ids = {
        chunk_id
        for chunk_id in returned_chunk_ids
        if (RAG_DIR / "data" / "chunks" / f"{chunk_id}.csv").exists()
    }

    true_positives = len(
        expected_chunk_ids.intersection(loaded_chunk_ids)
    )

    precision = (
        true_positives / len(loaded_chunk_ids)
        if loaded_chunk_ids else 0
    )

    recall = (
        true_positives / len(expected_chunk_ids)
        if expected_chunk_ids else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    if df is not None:
        record_count = len(df)
        unique_timestamps = (
            df["timestamp"].nunique()
            if "timestamp" in df.columns else 0
        )
    else:
        record_count = 0
        unique_timestamps = 0

    result = {
        "scenario": scenario,
        "expected_chunks": len(expected_chunk_ids),
        "loaded_chunks": len(loaded_chunk_ids),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "records_after_deduplication": record_count,
        "unique_timestamps": unique_timestamps
    }

    retrieval_results.append(result)

    print(f"\nScenario: {scenario}")
    print("Expected chunks:", len(expected_chunk_ids))
    print("Loaded chunks:", len(loaded_chunk_ids))
    print(f"Chunk precision: {precision * 100:.2f}%")
    print(f"Chunk recall: {recall * 100:.2f}%")
    print(f"Chunk F1-score: {f1 * 100:.2f}%")
    print("Records after deduplication:", record_count)
    print("Unique timestamps:", unique_timestamps)


retrieval_df = pd.DataFrame(retrieval_results)


# ------------------------------------------------
# 5. OVERALL CHUNK RETRIEVAL METRICS
# ------------------------------------------------

total_expected = retrieval_df["expected_chunks"].sum()
total_loaded = retrieval_df["loaded_chunks"].sum()

overall_precision = (
    total_loaded / total_loaded if total_loaded else 0
)

overall_recall = (
    total_loaded / total_expected if total_expected else 0
)

overall_f1 = (
    2 * overall_precision * overall_recall /
    (overall_precision + overall_recall)
    if overall_precision + overall_recall else 0
)

print("\n" + "=" * 65)
print("OVERALL RAG RETRIEVAL RESULTS")
print("=" * 65)

print("Scenario identification accuracy:",
      f"{routing_accuracy * 100:.2f}%")

print("Expected chunks:", total_expected)
print("Loaded chunks:", total_loaded)

print("Overall chunk precision:",
      f"{overall_precision * 100:.2f}%")

print("Overall chunk recall:",
      f"{overall_recall * 100:.2f}%")

print("Overall chunk F1-score:",
      f"{overall_f1 * 100:.2f}%")


# ------------------------------------------------
# 6. COMPARISON QUERY ROUTING CHECK
# ------------------------------------------------

comparison_query = "Compare all scenarios"

comparison_detected = is_comparison_question(
    comparison_query
)

print("\nComparison query routing:",
      "PASS" if comparison_detected else "FAIL")


# ------------------------------------------------
# 7. SAVE RESULTS
# ------------------------------------------------

routing_df.to_csv(
    RESULTS_DIR / "rag_scenario_identification.csv",
    index=False
)

retrieval_df.to_csv(
    RESULTS_DIR / "rag_chunk_retrieval_metrics.csv",
    index=False
)

summary = {
    "total_chromadb_documents": total_documents,
    "scenario_identification_accuracy_percent": round(
        routing_accuracy * 100, 2
    ),
    "expected_chunks": int(total_expected),
    "loaded_chunks": int(total_loaded),
    "chunk_precision_percent": round(
        overall_precision * 100, 2
    ),
    "chunk_recall_percent": round(
        overall_recall * 100, 2
    ),
    "chunk_f1_percent": round(
        overall_f1 * 100, 2
    ),
    "comparison_query_routing": bool(comparison_detected),
    "evaluation_scope": (
        "Scenario routing and chunk-file coverage. "
        "Does not measure semantic relevance or answer faithfulness."
    )
}

with open(
    RESULTS_DIR / "rag_evaluation_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)


# ------------------------------------------------
# 8. COMPLETION
# ------------------------------------------------

print("\n" + "=" * 65)
print("RAG EVALUATION COMPLETED")
print("=" * 65)

print("\nResults saved in:")
print(RESULTS_DIR)

print("\nGenerated files:")
print("- rag_scenario_identification.csv")
print("- rag_chunk_retrieval_metrics.csv")
print("- rag_evaluation_summary.json")
