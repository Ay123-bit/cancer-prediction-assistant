# Breast Cancer Classification Assistant

An educational machine learning project using the Wisconsin Diagnostic Breast Cancer dataset. It trains and compares traditional classifiers and provides a Streamlit interface for dataset patient predictions, model metrics, visualizations, and report image feature extraction.

> **Scope:** This is a student prototype, not a medical device. It is not clinically validated and must not be used for screening, diagnosis, or treatment decisions.

## Dataset

The project uses the Breast Cancer Wisconsin (Diagnostic) dataset: 569 records with 30 numerical measurements derived from fine needle aspirate (FNA) images. The target is `cancer` (`1` = malignant, `0` = benign).

- Raw data: `data/raw/breast_cancer.csv`
- Prepared splits: `data/processed/train.csv` and `data/processed/test.csv`
- Dataset information: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic)

## Models and evaluation

The project compares linear and logistic regression, PCA + logistic regression, a sigmoid model implemented from scratch, Random Forest, Gradient Boosting, SVM, KNN, MLP, Voting, and Stacking ensembles.

Evaluation includes 5-fold cross-validation and held-out test metrics such as accuracy, precision, recall, F1, and ROC-AUC. The advanced pipeline writes its leaderboard to `results/metrics/advanced_leaderboard.csv` and plots to `results/plots/`.

## Setup

Use Python 3.10 or newer. From the project directory, create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows Command Prompt
.venv\Scripts\activate
# PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements_genai.txt
```

## Train and evaluate

Run the baseline pipeline first, then the advanced pipeline:

```bash
python main.py
python advanced_main.py
```

The pipelines save trained model files under `models/`, metrics under `results/metrics/`, plots under `results/plots/`, and logs under `results/logs/`.

## Run the Streamlit assistant

The app uses Ollama for local chat and image understanding. Install Ollama separately, start its service, and pull the models used by the app:

```bash
ollama pull qwen2.5:3b
ollama pull gemma3:4b
streamlit run genai_app.py
```

Open the local URL printed by Streamlit. The app includes patient chat, model metrics and plots, report image extraction, and educational image generation. Voice input/output features depend on the configured packages and local network/service availability.

### Report image input

The image extraction flow expects all 30 named numerical features used by the Wisconsin dataset models. It asks the vision model to read the values and stops if required values are missing or invalid. It does not infer missing measurements. A report with only a diagnosis or a photograph without those measurements cannot be scored by these tabular models.

## Repository layout

```text
data/                 Dataset and prepared train/test splits
models/               Saved model artifacts
results/metrics/      Evaluation tables and summaries
results/plots/        Generated evaluation plots
src/                  Data, training, evaluation, and GenAI modules
main.py               Baseline training pipeline
advanced_main.py      Advanced models, tuning, ensembles, and leaderboard
genai_app.py          Streamlit assistant interface
```

## Reproducibility note

Saved `.pkl` files are included in this repository for convenience. They were produced by the training scripts above. For a fresh run, retrain them with the same compatible Python and scikit-learn versions used by the project dependencies.
