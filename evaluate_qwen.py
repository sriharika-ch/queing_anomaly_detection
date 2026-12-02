
"""
evaluate_qwen.py
----------------
Evaluates Qwen using the same request function and settings
used by the integrated anomaly detection program.

Does not retrain ML models or rebuild the RAG database.
"""

from pathlib import Path
import sys
import time
import json

import pandas as pd


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

RESULTS_DIR = PROJECT_DIR / "evaluation_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


# ------------------------------------------------------------
# IMPORT SHARED QWEN FUNCTIONS
# ------------------------------------------------------------

from qwen_explainer import (
    MODEL_NAME,
    GENERATION_OPTIONS,
    OLLAMA_TIMEOUT_SECONDS,
    check_ollama,
    get_rag_evidence,
    build_prompt,
    request_qwen,
    validate_answer
)


# ------------------------------------------------------------
# TEST CASES
# ------------------------------------------------------------

TEST_CASES = [

    {
        "name": "NORMAL",

        "ml_result": {
            "status": "NORMAL",
            "anomaly_type": None,
            "anomaly_probability": 2.0,
            "type_confidence": None
        }
    },

    {
        "name": "ARRIVAL_SURGE",

        "ml_result": {
            "status": "ANOMALY",
            "anomaly_type": "ARRIVAL_SURGE",
            "anomaly_probability": 98.0,
            "type_confidence": 97.0
        }
    }

]


OUTPUT_FILE = (
    RESULTS_DIR / "qwen_evaluation_results.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR / "qwen_evaluation_summary.json"
)


# ------------------------------------------------------------
# 1. CHECK OLLAMA
# ------------------------------------------------------------

print("\n" + "=" * 60, flush=True)
print("QWEN 3:4B EVALUATION", flush=True)
print("=" * 60, flush=True)

print("\nModel:", MODEL_NAME, flush=True)

print(
    "Generation settings:",
    GENERATION_OPTIONS,
    flush=True
)

print(
    f"Timeout: {OLLAMA_TIMEOUT_SECONDS:.0f} seconds",
    flush=True
)

ok, message = check_ollama()

print("\nOllama status:", message, flush=True)

if not ok:
    raise SystemExit(
        "Ollama or Qwen model is unavailable."
    )


# ------------------------------------------------------------
# 2. RUN EVALUATION
# ------------------------------------------------------------

results = []

for index, test in enumerate(TEST_CASES, start=1):

    scenario = test["name"]

    ml_result = test["ml_result"]

    print(
        f"\nTEST {index}/{len(TEST_CASES)}: {scenario}",
        flush=True
    )

    print("Retrieving RAG evidence...", flush=True)

    evidence, evidence_error = get_rag_evidence(
        scenario
    )

    evidence_available = (
        evidence is not None
        and bool(str(evidence).strip())
        and evidence_error is None
    )

    print(
        "Evidence:",
        "AVAILABLE" if evidence_available else "UNAVAILABLE",
        flush=True
    )

    if evidence_error:
        print(
            "Evidence detail:",
            evidence_error,
            flush=True
        )

    prompt = build_prompt(
        ml_result,
        {},
        evidence
    )

    print(
        "Sending request through shared Qwen function...",
        flush=True
    )

    start_time = time.perf_counter()

    answer, request_error = request_qwen(prompt)

    elapsed = time.perf_counter() - start_time

    request_success = (
        answer is not None
        and bool(answer.strip())
    )

    if request_success:

        format_valid, format_error = validate_answer(
            answer
        )

    else:

        format_valid = False

        format_error = (
            request_error or "No answer generated."
        )

    evidence_section_nonempty = False

    if request_success:

        marker = "Evidence from the data:"
        next_heading = "Interpretation (not confirmed fact):"

        if marker in answer:

            section = answer.split(marker, 1)[1]

            if next_heading in section:

                section = section.split(
                    next_heading,
                    1
                )[0]

            evidence_section_nonempty = bool(
                section.strip()
            )

    print(
        "Request:",
        "PASS" if request_success else "FAIL",
        flush=True
    )

    print(
        "Format:",
        "PASS" if format_valid else "FAIL",
        flush=True
    )

    print(
        "Evidence section:",
        "NON-EMPTY" if evidence_section_nonempty else "EMPTY",
        flush=True
    )

    print(
        f"Generation time: {elapsed:.2f} seconds",
        flush=True
    )

    if request_error:

        print(
            "Request error:",
            request_error,
            flush=True
        )

    if format_error:

        print(
            "Format detail:",
            format_error,
            flush=True
        )

    if answer:

        print("\nGENERATED ANSWER:\n", flush=True)

        print(answer, flush=True)

    results.append({

        "scenario": scenario,

        "evidence_available": evidence_available,

        "request_success": request_success,

        "format_compliance": format_valid,

        "evidence_section_nonempty": evidence_section_nonempty,

        "generation_time_seconds": round(elapsed, 3),

        "error": request_error or format_error or "",

        "answer": answer or ""

    })

    # Save after each completed test.
    pd.DataFrame(results).to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        "Current test result saved.",
        flush=True
    )


# ------------------------------------------------------------
# 3. CALCULATE METRICS
# ------------------------------------------------------------

df = pd.DataFrame(results)

total = len(df)


def percentage(column):

    if total == 0:
        return 0.0

    return round(
        float(df[column].mean()) * 100,
        2
    )


successful_times = df.loc[
    df["request_success"],
    "generation_time_seconds"
]

average_time = (

    round(
        float(successful_times.mean()),
        3
    )

    if not successful_times.empty

    else None
)


summary = {

    "model": MODEL_NAME,

    "generation_options": GENERATION_OPTIONS,

    "request_timeout_seconds": OLLAMA_TIMEOUT_SECONDS,

    "total_test_cases": total,

    "request_success_rate_percent": percentage(
        "request_success"
    ),

    "format_compliance_rate_percent": percentage(
        "format_compliance"
    ),

    "evidence_availability_rate_percent": percentage(
        "evidence_available"
    ),

    "nonempty_evidence_section_rate_percent": percentage(
        "evidence_section_nonempty"
    ),

    "average_generation_time_seconds": average_time,

    "evaluation_scope": (
        "Two representative generated explanations: NORMAL and "
        "ARRIVAL_SURGE. Checks request completion, required heading "
        "format, and whether the evidence section is non-empty. "
        "Does not independently measure factual correctness, "
        "hallucination rate, or semantic faithfulness."
    )

}


with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ------------------------------------------------------------
# 4. DISPLAY RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 60, flush=True)

print(
    "QWEN EVALUATION SUMMARY",
    flush=True
)

print("=" * 60, flush=True)

for key, value in summary.items():

    print(
        f"{key}: {value}",
        flush=True
    )


print("\nDetailed results:", OUTPUT_FILE, flush=True)

print("Summary:", SUMMARY_FILE, flush=True)

print(
    "\nQWEN EVALUATION COMPLETED",
    flush=True
)
