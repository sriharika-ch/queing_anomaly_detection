# Banking Queue Anomaly Detection Using Machine Learning and RAG

## Project Overview

This project detects abnormal conditions in a simulated banking transaction queue using Machine Learning (ML), Retrieval-Augmented Generation (RAG), and Qwen 3:4B through Ollama.

The system accepts queue parameters from the user, predicts whether the queue is operating normally or experiencing an anomaly, identifies the predicted anomaly type, retrieves relevant historical evidence, and produces an explanation with suggested corrective actions.

## Technologies Used

- Python
- NumPy and Pandas
- Scikit-learn
- Random Forest Classifier
- ChromaDB
- Retrieval-Augmented Generation (RAG)
- Ollama
- Qwen 3:4B

## System Architecture

1. **Dataset generation:** A Python simulation generates banking queue observations.
2. **ML training:** Two Random Forest models are trained:
   - Binary classification: normal or anomaly.
   - Multiclass classification: identifies the anomaly type.
3. **RAG preparation:** Queue records are processed into documents and stored in a ChromaDB vector database.
4. **User input:** The integrated application asks the user to enter queue parameters.
5. **ML prediction:** The trained models predict the queue condition and anomaly type.
6. **Evidence retrieval:** RAG retrieves relevant historical queue evidence.
7. **Explanation:** The explanation component uses Qwen through Ollama when a suitable response is available, with a Python-based fallback.
8. **Final report:** The application displays the prediction, retrieved evidence, interpretation, and suggested corrective actions.

## Anomaly Types

The system considers the following queue conditions:

- ARRIVAL_SURGE
- SERVICE_SLOWDOWN
- LONG_SERVICE_BLOCKAGE
- BUFFER_OVERFLOW
- CUSTOMER_ABANDONMENT

The normal condition is labelled NORMAL.

## Dataset

The project uses `banking_queue_dataset.csv`, containing 2,400 simulated queue observations.

The dataset includes queue length, system occupancy, arrival and service activity, waiting time, server utilization, throughput, transaction-channel activity, and other queue-related measurements.

The ML training process uses 37 numeric input features and excludes target labels and other fields that could reveal the answer directly.

## Machine Learning

Two Random Forest classification models are trained:

- Binary model for normal-versus-anomaly detection.
- Multiclass model for anomaly-type classification.

The trained models and feature-column information are saved in the `models/` directory.

The evaluation reports and confusion matrices are available in `evaluation_results/`.

## Retrieval-Augmented Generation

The RAG component uses ChromaDB to store and retrieve historical queue evidence.

The knowledge base contains 34 scenario-specific documents covering normal operation, anomaly scenarios, and system recovery.

Retrieved evidence provides historical context for the ML prediction. It is not itself a guarantee that a particular corrective action is appropriate.

## Project Structure

```text
queing_system_project/
│
├── banking_queue_dataset.csv
├── simulation_data.py
├── ml_training_code.py
├── evaluate_models.py
├── evaluate_rag.py
├── evaluate_qwen.py
├── integrated_anomaly_detection.py
├── qwen_explainer.py
├── Requirements.txt
├── README.md
│
├── models/
│   ├── binary_model.joblib
│   ├── type_model.joblib
│   └── feature_columns.joblib
│
├── rag/
│   ├── preprocess_data.py
│   ├── chunks_doc.py
│   ├── chunk_data.py
│   ├── create_vector_db.py
│   ├── search_vector_db.py
│   ├── generate_answer.py
│   ├── test_ollama.py
│   ├── chroma_db/
│   └── data/
│
└── evaluation_results/
    ├── binary_classification_report.csv
    ├── binary_confusion_matrix.csv
    ├── anomaly_type_classification_report.csv
    ├── anomaly_type_confusion_matrix.csv
    ├── evaluation_summary.json
    ├── rag_evaluation_summary.json
    └── qwen_evaluation_summary.json
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sriharika-ch/queing_anomaly_detection.git
cd queing_anomaly_detection
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r Requirements.txt
```

### 4. Install and configure Ollama

Install Ollama from:

https://ollama.com/

Download the Qwen model:

```bash
ollama pull qwen3:4b
```

Make sure Ollama is running before starting the integrated application.

## Running the Project

Run the integrated anomaly detection application:

```bash
python integrated_anomaly_detection.py
```

The application will:

1. Load the saved ML models.
2. Check the Ollama connection.
3. Ask the user to enter queue parameter values.
4. Predict the queue condition and anomaly type.
5. Retrieve relevant RAG evidence.
6. Generate an interpretation and suggested corrective actions.
7. Display the final report.

Enter `MODEL` to test another queue condition or `EXIT` to stop the application.

## Evaluation

Evaluation scripts are provided for the ML models, RAG retrieval, and Qwen explanation component.

Run them using:

```bash
python evaluate_models.py
python evaluate_rag.py
python evaluate_qwen.py
```

Generated evaluation reports are stored in `evaluation_results/`.

## Limitations

- The dataset is generated through simulation and may not represent every real-world banking environment.
- Evaluation results on simulated data do not guarantee performance on live banking transaction systems.
- Randomly splitting related simulated observations can result in overly optimistic evaluation metrics.
- RAG provides historical evidence for context; retrieved records should not be treated as live monitoring data.
- Qwen-generated explanations may require validation. The integrated application includes a Python-based fallback when a suitable Qwen response is unavailable.

## Future Enhancements

- Integrate real-time banking queue data.
- Develop a live monitoring dashboard.
- Improve evaluation using independent test scenarios.
- Extend the system with additional anomaly types.
- Improve explanation quality and validation.
- Integrate automated alerts for abnormal queue conditions.

GitHub: https://github.com/sriharika-ch