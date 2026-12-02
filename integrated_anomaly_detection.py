
"""
integrated_anomaly_detection.py

Banking Queue Anomaly Detection:
Saved ML Models + Existing RAG + Qwen 3:4B

Existing files are reused:
- models/binary_model.joblib
- models/type_model.joblib
- models/feature_columns.joblib
- qwen_explainer.py
- rag/chroma_db/

This program does not retrain the ML models.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from qwen_explainer import explain_prediction, check_ollama


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"

BINARY_MODEL_PATH = MODELS_DIR / "binary_model.joblib"
TYPE_MODEL_PATH = MODELS_DIR / "type_model.joblib"
FEATURES_PATH = MODELS_DIR / "feature_columns.joblib"


# ============================================================
# 2. LOAD SAVED ML MODELS
# ============================================================

def load_models():

    required_files = [
        BINARY_MODEL_PATH,
        TYPE_MODEL_PATH,
        FEATURES_PATH
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required model file not found: {file_path}"
            )

    binary_model = joblib.load(BINARY_MODEL_PATH)
    type_model = joblib.load(TYPE_MODEL_PATH)
    feature_columns = joblib.load(FEATURES_PATH)

    if len(feature_columns) != binary_model.n_features_in_:
        raise ValueError(
            "Binary model feature count does not match feature_columns."
        )

    if len(feature_columns) != type_model.n_features_in_:
        raise ValueError(
            "Type model feature count does not match feature_columns."
        )

    if list(binary_model.classes_) != [0, 1]:
        raise ValueError(
            "Unexpected binary model classes. Expected [0, 1]."
        )

    print("\nSaved ML models loaded successfully.")
    print("Total input features:", len(feature_columns))

    return binary_model, type_model, feature_columns


# ============================================================
# 3. ACCEPT USER INPUT
# ============================================================

def get_user_input(feature_columns):

    input_values = {}

    print("\n" + "=" * 65)
    print("              ENTER BANKING QUEUE PARAMETERS")
    print("=" * 65)

    print("Enter one numerical value for each parameter.")
    print("Type NA if a value is unavailable.")
    print("Type EXIT at any prompt to stop.")

    for index, feature in enumerate(feature_columns, start=1):

        while True:

            value = input(
                f"{index}. {feature} : "
            ).strip()

            if value.lower() in ["exit", "quit", "q"]:
                return None

            if value.upper() in ["NA", "NAN", ""]:
                input_values[feature] = np.nan
                break

            try:
                numeric_value = float(value)

                if not np.isfinite(numeric_value):
                    print(
                        "Enter a finite numerical value or NA."
                    )
                    continue

                input_values[feature] = numeric_value
                break

            except ValueError:
                print(
                    "Invalid input. Enter a numerical value or NA."
                )

    return input_values


# ============================================================
# 4. PREPARE MODEL INPUT
# ============================================================

def prepare_model_input(input_values, feature_columns):

    input_data = pd.DataFrame(
        [[input_values[column] for column in feature_columns]],
        columns=feature_columns
    )

    return input_data


# ============================================================
# 5. PERFORM ML PREDICTION
# ============================================================

def predict_queue(
    input_data,
    binary_model,
    type_model
):

    binary_prediction = int(
        binary_model.predict(input_data)[0]
    )

    binary_probabilities = binary_model.predict_proba(
        input_data
    )[0]

    binary_classes = list(binary_model.classes_)

    anomaly_probability = float(
        binary_probabilities[binary_classes.index(1)] * 100
    )

    normal_probability = float(
        binary_probabilities[binary_classes.index(0)] * 100
    )

    if binary_prediction == 0:

        ml_result = {
            "status": "NORMAL",
            "anomaly_type": None,
            "anomaly_probability": anomaly_probability,
            "type_confidence": None
        }

    else:

        predicted_type = type_model.predict(
            input_data
        )[0]

        type_probabilities = type_model.predict_proba(
            input_data
        )[0]

        type_classes = list(type_model.classes_)

        predicted_type_index = type_classes.index(
            predicted_type
        )

        type_confidence = float(
            type_probabilities[predicted_type_index] * 100
        )

        ml_result = {
            "status": "ANOMALY",
            "anomaly_type": str(predicted_type),
            "anomaly_probability": anomaly_probability,
            "type_confidence": type_confidence
        }

    return ml_result, normal_probability


# ============================================================
# 6. DISPLAY ML PREDICTION
# ============================================================

def display_ml_result(ml_result, normal_probability):

    print("\n" + "=" * 65)
    print("                 MACHINE LEARNING RESULT")
    print("=" * 65)

    if ml_result["status"] == "NORMAL":

        print("QUEUE STATUS        : NORMAL")
        print("PREDICTED TYPE      : NORMAL")

        print(
            f"NORMAL PROBABILITY  : {normal_probability:.2f}%"
        )

        print(
            f"ANOMALY PROBABILITY : "
            f"{ml_result['anomaly_probability']:.2f}%"
        )

    else:

        print("QUEUE STATUS        : ANOMALY DETECTED")

        print(
            f"PREDICTED TYPE      : {ml_result['anomaly_type']}"
        )

        print(
            f"ANOMALY PROBABILITY : "
            f"{ml_result['anomaly_probability']:.2f}%"
        )

        print(
            f"TYPE CONFIDENCE     : "
            f"{ml_result['type_confidence']:.2f}%"
        )

    print("=" * 65)


# ============================================================
# 7. CONNECT ML RESULT TO EXISTING RAG + QWEN
# ============================================================

def run_rag_and_qwen(ml_result, input_values):

    print("\n" + "=" * 65)
    print("                  RAG EVIDENCE RETRIEVAL")
    print("=" * 65)

    print("Sending the actual ML prediction to the existing RAG system...")

    output = explain_prediction(
        ml_result,
        input_values
    )

    if output["evidence"]:

        print("\nRETRIEVED EVIDENCE:")
        print("-" * 65)
        print(output["evidence"])

    else:

        print("\nRAG EVIDENCE UNAVAILABLE:")
        print(output["evidence_error"])

    print("\n" + "=" * 65)
    print("                  QWEN 3:4B EXPLANATION")
    print("=" * 65)

    if output["explanation"]:

        print(output["explanation"])

    else:

        print("Qwen explanation unavailable.")
        print("Reason:", output["explanation_error"])

    print("=" * 65)


# ============================================================
# 8. MAIN PROGRAM
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("       BANKING QUEUE ANOMALY DETECTION SYSTEM")
    print("                  ML + RAG + QWEN")
    print("=" * 65)

    try:

        binary_model, type_model, feature_columns = load_models()

    except Exception as error:

        print("\nMODEL LOADING ERROR:")
        print(error)
        return

    # Check Ollama without stopping ML predictions if unavailable.
    ollama_available, ollama_message = check_ollama()

    print("\nQWEN STATUS:")
    print(ollama_message)

    if not ollama_available:
        print(
            "ML predictions can continue, but Qwen explanations "
            "may be unavailable."
        )

    print("\nSystem initialization completed.")
    print("You can now enter banking queue parameters.")

    # Continuous prediction loop
    while True:

        input_values = get_user_input(feature_columns)

        if input_values is None:

            print("\nPrediction program stopped.")
            break

        try:

            input_data = prepare_model_input(
                input_values,
                feature_columns
            )

            # ML prediction
            ml_result, normal_probability = predict_queue(
                input_data,
                binary_model,
                type_model
            )

            # Display ML result
            display_ml_result(
                ml_result,
                normal_probability
            )

            # RAG retrieval and Qwen explanation
            run_rag_and_qwen(
                ml_result,
                input_values
            )

        except Exception as error:

            print("\nPREDICTION ERROR:")
            print(error)
            print("Please check your input and model files.")

        print("\n" + "=" * 65)
        print("Prediction completed.")

        choice = input(
            "Type MODEL to test another queue condition "
            "or EXIT to stop: "
        ).strip().lower()

        if choice in ["exit", "quit", "q"]:

            print("\nBanking Queue Anomaly Detection stopped.")
            break

        elif choice == "model":

            print("\nStarting the next prediction...")

        else:

            print("\nUnrecognised command. Type MODEL or EXIT.")
            break


# ============================================================
# 9. EXECUTION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
