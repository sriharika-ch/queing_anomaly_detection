
"""
qwen_explainer.py
-----------------
Connects saved ML predictions and existing RAG evidence to Qwen 3:4B.

Uses one shared Ollama client and common generation settings for
both the integrated program and Qwen evaluation.
"""

import re
import sys
from pathlib import Path

import ollama


# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

MODEL_NAME = "qwen3:4b"

OLLAMA_TIMEOUT_SECONDS = 180.0
GENERATION_OPTIONS = {
    "temperature": 0.1,
    "num_ctx": 2048,
    "num_predict": 150
}

PROJECT_DIR = Path(__file__).resolve().parent
RAG_DIR = PROJECT_DIR / "rag"

OLLAMA_CLIENT = ollama.Client(
    timeout=OLLAMA_TIMEOUT_SECONDS
)

REQUIRED_HEADINGS = [
    "Summary:",
    "Evidence from the data:",
    "Interpretation (not confirmed fact):",
    "Possible corrective actions:"
]

KEY_PARAMETERS = [
    "configured_arrival_rate",
    "service_multiplier",
    "queue_length",
    "system_occupancy",
    "arrivals_this_second",
    "served_this_second",
    "dropped_this_second",
    "abandoned_this_second",
    "average_waiting_time",
    "maximum_waiting_time",
    "server_utilization",
    "throughput_per_second",
    "drop_rate",
    "abandonment_rate"
]


# ------------------------------------------------------------
# 1. CHECK OLLAMA
# ------------------------------------------------------------

def check_ollama():

    try:
        response = OLLAMA_CLIENT.list()

    except Exception as error:
        return False, (
            "Cannot connect to Ollama. Open the Ollama application. "
            f"Details: {error}"
        )

    try:
        models = getattr(response, "models", None)

        if models is None:
            models = response["models"]

        names = []

        for item in models:

            name = getattr(item, "model", None)

            if name is None and isinstance(item, dict):
                name = item.get("model") or item.get("name")

            if name:
                names.append(str(name))

    except Exception as error:
        return False, f"Could not read Ollama model list: {error}"

    if any(
        name == MODEL_NAME or name.startswith(MODEL_NAME + ":")
        for name in names
    ):
        return True, f"Ollama is running and {MODEL_NAME} is available."

    return False, f"{MODEL_NAME} was not found. Run: ollama pull {MODEL_NAME}"


# ------------------------------------------------------------
# 2. RETRIEVE RAG EVIDENCE
# ------------------------------------------------------------

def get_rag_evidence(scenario_label):

    try:

        rag_path = str(RAG_DIR)

        if rag_path not in sys.path:
            sys.path.insert(0, rag_path)

        from search_vector_db import generate_scenario_evidence

        evidence = generate_scenario_evidence(scenario_label)

        if not evidence or not str(evidence).strip():
            return None, "The RAG system returned no evidence."

        evidence = str(evidence).strip()

        if evidence.startswith("No data available"):
            return None, evidence

        return evidence, None

    except Exception as error:
        return None, f"RAG retrieval failed: {error}"


# ------------------------------------------------------------
# 3. FORMAT INPUT PARAMETERS
# ------------------------------------------------------------

def format_parameters(input_values):

    lines = []

    for name in KEY_PARAMETERS:

        if name not in input_values:
            continue

        value = input_values[name]

        try:
            if value != value:
                continue
        except Exception:
            pass

        lines.append(f"- {name}: {value}")

    return "\n".join(lines) if lines else "- No parameters available"


# ------------------------------------------------------------
# 4. BUILD QWEN PROMPT
# ------------------------------------------------------------


def build_prompt(ml_result, input_values, evidence_text):

    status = ml_result["status"]
    anomaly_type = ml_result.get("anomaly_type")

    ml_lines = [f"ML prediction: {status}"]

    if status == "ANOMALY" and anomaly_type:
        ml_lines.append(f"Predicted anomaly type: {anomaly_type}")

    if ml_result.get("anomaly_probability") is not None:
        ml_lines.append(
            f"Anomaly probability: "
            f"{ml_result['anomaly_probability']:.2f}%"
        )

    if ml_result.get("type_confidence") is not None:
        ml_lines.append(
            f"Anomaly type confidence: "
            f"{ml_result['type_confidence']:.2f}%"
        )

    ml_text = "\n".join(ml_lines)

    evidence_block = (
        str(evidence_text).strip()
        if evidence_text
        else "No relevant evidence was retrieved."
    )

    if status == "NORMAL":
        case_instruction = """
The ML prediction is NORMAL.
State that the queue is predicted to be in a normal condition.
Do not describe an anomaly or recommend corrective actions.
Under Possible corrective actions, write:
No corrective action is needed based on this prediction.
"""
    else:
        case_instruction = f"""
The ML prediction is ANOMALY.
The predicted anomaly type is: {anomaly_type}
Explain this predicted condition using the supplied inputs and evidence.
Suggest actions only when supported by the evidence.
"""

    prompt = f"""
/no_think

You explain predictions from a simulated banking queue anomaly detection system.

The ML model has already made the prediction. Your task is only to explain it.

Rules:
- Never change the ML prediction.
- Use only the supplied ML result, input parameters and retrieved evidence.
- Do not invent facts, values, causes or observations.
- Do not calculate new values.
- Treat the dataset as simulated data, not real bank data.
- Waiting times are measured in seconds.
- Server utilization is a ratio between 0 and 1.
- Clearly distinguish observed evidence from possible interpretations.
- If evidence is insufficient, explicitly say so.
- Use simple language and short sentences.
- Do not repeat these instructions.

Case-specific instruction:
{case_instruction}

ML RESULT:
{ml_text}

INPUT PARAMETERS:
{format_parameters(input_values)}

RETRIEVED RAG EVIDENCE:
{evidence_block}

Write the explanation using exactly these four headings:

Summary:
State the ML prediction and its predicted anomaly type, if applicable.

Evidence from the data:
Mention relevant facts found in the supplied input parameters or retrieved evidence.
If none are relevant, state that clearly.

Interpretation (not confirmed fact):
Explain what the evidence may indicate. Do not present assumptions as confirmed facts.

Possible corrective actions:
For NORMAL, use the exact instruction given above.
For ANOMALY, provide only evidence-supported actions. If none are supported, say so.

Return only these four sections. Do not add an introduction or conclusion.
"""

    return prompt.strip()



# ------------------------------------------------------------
# 5. CLEAN QWEN RESPONSE
# ------------------------------------------------------------

def clean_answer(raw_text):

    if not isinstance(raw_text, str):
        return ""

    text = raw_text

    # Remove thinking blocks.
    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    text = re.sub(
        r"</?think>",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Find Summary heading.
    summary_pattern = re.compile(
        r"(?im)^\s*(?:\*\*)?Summary:\s*(?:\*\*)?"
    )

    matches = list(summary_pattern.finditer(text))

    if not matches:
        return ""

    text = text[matches[-1].start():].strip()

    heading_patterns = [
        (
            r"(?im)^\s*(?:\*\*)?Summary:\s*(?:\*\*)?",
            "Summary:"
        ),
        (
            r"(?im)^\s*(?:\*\*)?Evidence(?: from the data)?:\s*(?:\*\*)?",
            "Evidence from the data:"
        ),
        (
            r"(?im)^\s*(?:\*\*)?Interpretation"
            r"(?:\s*\(not confirmed fact\))?:\s*(?:\*\*)?",
            "Interpretation (not confirmed fact):"
        ),
        (
            r"(?im)^\s*(?:\*\*)?Possible corrective actions:\s*(?:\*\*)?",
            "Possible corrective actions:"
        )
    ]

    for pattern, replacement in heading_patterns:

        text = re.sub(
            pattern,
            replacement + "\n",
            text
        )

    return text.strip()


# ------------------------------------------------------------
# 6. VALIDATE RESPONSE
# ------------------------------------------------------------

def validate_answer(answer):

    if not answer or not answer.strip():
        return False, "Qwen did not return a valid structured answer."

    positions = []

    for heading in REQUIRED_HEADINGS:

        matches = list(re.finditer(
            r"(?im)^\s*" + re.escape(heading) + r"\s*$",
            answer
        ))

        if not matches:
            return False, f"Required heading missing: {heading}"

        if len(matches) > 1:
            return False, f"Required heading appears more than once: {heading}"

        positions.append(matches[0].start())

    if positions != sorted(positions):
        return False, "The required headings are not in the correct order."

    return True, None


# ------------------------------------------------------------
# 7. SEND REQUEST TO QWEN
# ------------------------------------------------------------

def request_qwen(prompt):

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    try:

        response = OLLAMA_CLIENT.chat(
            model=MODEL_NAME,
            messages=messages,
            options=GENERATION_OPTIONS,
            think=False
        )

        message = getattr(response, "message", None)

        if message is None:
            message = response["message"]

        raw_answer = getattr(message, "content", None)

        if raw_answer is None and isinstance(message, dict):
            raw_answer = message.get("content", "")

        answer = clean_answer(raw_answer or "")

        if not answer:
            return None, (
                "Qwen returned an empty response "
                "or no Summary heading."
            )

        return answer, None

    except Exception as error:
        return None, f"Qwen request failed: {error}"


def ask_qwen(prompt):

    answer, request_error = request_qwen(prompt)

    if request_error:
        return None, request_error

    valid, validation_error = validate_answer(answer)

    if not valid:
        return None, (
            "Qwen response validation failed: "
            f"{validation_error}"
        )

    return answer, None


# ------------------------------------------------------------
# 8. INTEGRATION FUNCTION
# ------------------------------------------------------------




def generate_interpretation(ml_result, input_values, evidence):
    """Generate an interpretation using Qwen with a safe fallback."""

    status = ml_result["status"]
    anomaly_type = ml_result.get("anomaly_type") or "NONE"

    prompt = f"""
/no_think
ML prediction: {status}
Anomaly type: {anomaly_type}

Queue parameters:
{format_parameters(input_values)}

Evidence:
{str(evidence)[:1500]}

In two short sentences, describe the queue condition.
Return only the two sentences. Do not explain your instructions.
"""

    try:
        response = OLLAMA_CLIENT.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            options={
                "temperature": 0.1,
                "num_ctx": 2048,
                "num_predict": 100
            },
            think=False
        )

        message = getattr(response, "message", None)
        if message is None:
            message = response["message"]

        answer = getattr(message, "content", None)
        if answer is None and isinstance(message, dict):
            answer = message.get("content", "")

        answer = re.sub(
            r"<think>.*?</think>",
            "",
            str(answer or ""),
            flags=re.IGNORECASE | re.DOTALL
        ).strip()

        invalid_phrases = [
            "we are given",
            "we are to write",
            "let's analyze",
            "constraints:",
            "important:",
            "sentence 1:",
            "sentence 2:"
        ]

        if answer and not any(
            phrase in answer.lower() for phrase in invalid_phrases
        ):
            return answer

    except Exception as error:
        print("Qwen interpretation unavailable:", error)

    # Reliable Python-generated fallback
    if status == "NORMAL":
        queue_length = input_values.get("queue_length", 0)
        waiting_time = input_values.get("average_waiting_time", 0)
        dropped = input_values.get("dropped_this_second", 0)

        return (
            f"The ML model classified the queue as NORMAL, "
            f"with a current queue length of {queue_length} "
            f"and average waiting time of {waiting_time}. "
            f"The supplied parameters show {dropped} dropped "
            f"transactions in this observation; the retrieved "
            f"normal-scenario evidence provides historical context."
        )

    return (
        f"The ML model classified the queue as ANOMALY, "
        f"with the predicted anomaly type {anomaly_type}. "
        f"The retrieved evidence provides historical context "
        f"for this scenario; the prediction should be reviewed "
        f"alongside the current queue parameters."
    )



def explain_prediction(ml_result, input_values):
    """Combine deterministic report sections with Qwen interpretation."""

    status = ml_result["status"]
    anomaly_type = ml_result.get("anomaly_type")

    scenario_label = (
        "NORMAL" if status == "NORMAL" else anomaly_type
    )

    if not scenario_label:
        return {
            "evidence": None,
            "evidence_error": "No anomaly type was supplied.",
            "explanation": None,
            "explanation_error": "Cannot identify the RAG scenario."
        }

    evidence, evidence_error = get_rag_evidence(scenario_label)

    # Section 1: Summary
    summary = (
        f"The ML model predicts {status} queue conditions."
    )

    if status == "ANOMALY":
        summary += f" Predicted anomaly type: {anomaly_type}."

    summary += (
        f" Normal probability: "
        f"{ml_result.get('normal_probability', 0):.2f}%."
        if ml_result.get("normal_probability") is not None
        else ""
    )

    # Section 2: Evidence
    evidence_section = (
        "Input parameters:\n"
        + format_parameters(input_values)
        + "\n\nRetrieved RAG evidence:\n"
        + (
            str(evidence)[:4000]
            if evidence
            else "No relevant RAG evidence was retrieved."
        )
    )

    # Section 3: Interpretation from Qwen
    interpretation_error = None

    try:
        interpretation = generate_interpretation(
            ml_result,
            input_values,
            evidence
        )
    except Exception as error:
        interpretation = (
            "A detailed interpretation could not be generated "
            "by Qwen. Refer to the ML prediction and retrieved "
            "evidence above."
        )
        interpretation_error = str(error)

    # Section 4: Corrective actions
    if status == "NORMAL":
        actions = (
            "No corrective action is needed based on this prediction."
        )
    else:
        actions = (
            f"The queue has been classified as {anomaly_type}. "
            "Review the retrieved evidence and monitor the relevant "
            "queue parameters before taking corrective action."
        )

    explanation = (
        f"Summary:\n{summary}\n\n"
        f"Evidence from the data:\n{evidence_section}\n\n"
        f"Interpretation (not confirmed fact):\n{interpretation}\n\n"
        f"Possible corrective actions:\n{actions}"
    )

    return {
        "evidence": evidence,
        "evidence_error": evidence_error,
        "explanation": explanation,
        "explanation_error": interpretation_error
    }


# ------------------------------------------------------------
# 9. SELF-TEST
# ------------------------------------------------------------

if __name__ == "__main__":

    mode = (
        sys.argv[1].lower()
        if len(sys.argv) > 1
        else "anomaly"
    )

    print("=" * 55)
    print("QWEN EXPLAINER SELF-TEST (" + mode.upper() + ")")
    print("=" * 55)

    ok, message = check_ollama()

    print("Ollama check:", message)

    if not ok:
        sys.exit(1)

    if mode == "normal":

        test_result = {
            "status": "NORMAL",
            "anomaly_type": None,
            "anomaly_probability": 3.0,
            "type_confidence": None
        }

        test_inputs = {
            "configured_arrival_rate": 0.32,
            "service_multiplier": 1.0,
            "queue_length": 2,
            "system_occupancy": 3,
            "arrivals_this_second": 0,
            "served_this_second": 1,
            "dropped_this_second": 0,
            "average_waiting_time": 4.1,
            "maximum_waiting_time": 9.0,
            "server_utilization": 0.5
        }

    else:

        test_result = {
            "status": "ANOMALY",
            "anomaly_type": "ARRIVAL_SURGE",
            "anomaly_probability": 99.0,
            "type_confidence": 95.0
        }

        test_inputs = {
            "configured_arrival_rate": 1.05,
            "service_multiplier": 1.0,
            "queue_length": 24,
            "system_occupancy": 25,
            "arrivals_this_second": 2,
            "served_this_second": 0,
            "dropped_this_second": 1,
            "average_waiting_time": 18.5,
            "maximum_waiting_time": 40.2,
            "server_utilization": 1.0
        }

    print("(These are made-up TEST values, not a real prediction.)")
    print("Fetching evidence and asking Qwen... please wait.\n")

    output = explain_prediction(
        test_result,
        test_inputs
    )
    print("\nQWEN ERROR:", output["explanation_error"])

    print("---- RAG EVIDENCE ----")

    print(
        output["evidence"]
        or ("ERROR: " + str(output["evidence_error"]))
    )

    print("\n---- QWEN EXPLANATION ----")

    print(
        output["explanation"]
        or ("ERROR: " + str(output["explanation_error"]))
    )

