# Breast Cancer Classification with MLP

A step-by-step implementation of a complete machine learning pipeline using an **MLP** neural network in **PyTorch** for tabular breast cancer classification (Breast Cancer Wisconsin dataset).

This project is built with an educational goal and a "from scratch to result" approach — every stage is designed to be independent, runnable, and reproducible.

---

## 🎯 Project Goals

- Implement a full ML pipeline: from raw data loading to final evaluation
- Get hands-on experience with MLPs in PyTorch on a real-world problem
- Compare against simple baselines (Logistic Regression / Random Forest)
- Document every step with clean git commits

---

## ✨ Features

- 📦 Modular structure, easily adaptable to other tabular datasets
- 🔁 Reproducible pipeline via `config.yaml`
- 📊 Comprehensive evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix
- 🧪 Hyperparameter experiments with tracked results
- 📈 Saved plots and final model for reuse

---

## 🗂 Project Structure

```
mlp-breast-cancer/
├── data/
│   ├── raw/              # Raw dataset (CSV from Kaggle)
│   └── processed/        # Processed data
├── notebooks/            # EDA notebooks
├── src/
│   ├── __init__.py
│   ├── data.py           # Data loading
│   ├── preprocess.py     # Preprocessing & split
│   ├── model.py          # MLP architecture
│   ├── train.py          # Training loop
│   └── evaluate.py       # Evaluation & model saving
├── experiments/          # Hyperparameter experiment results
├── reports/
│   └── figures/          # Plots and visual outputs
├── main.py               # Full pipeline runner
├── config.yaml           # Project configuration
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📥 Dataset

**Breast Cancer Wisconsin (Diagnostic)** dataset from Kaggle/UCI.

- **Source:** [Kaggle — Breast Cancer Wisconsin](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
- **Samples:** 569
- **Features:** 30 (after dropping empty columns and the ID)
- **Classes:** Malignant / Benign

To get the dataset:

1. Download `data.csv` from the link above
2. Place it at `data/raw/data.csv`

> ⚠️ The `data/raw/` directory is listed in `.gitignore`, so raw data is not pushed to GitHub.

---

## ⚙️ Installation

Requirements: Python 3.10+

```bash
# Clone the repository
git clone https://github.com/<USERNAME>/mlp-breast-cancer.git
cd mlp-breast-cancer

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

Run the full end-to-end pipeline (data loading → preprocessing → training → evaluation):

```bash
python main.py --config config.yaml
```

All hyperparameters, paths, and settings are controlled via `config.yaml`.

---

## 🗺 Roadmap

- [x] **Step 1** — Project structure, base files, README
- [ ] **Step 2** — Data loading from CSV and short EDA
- [ ] **Step 3** — Preprocessing (scaling, split)
- [ ] **Step 4** — MLP model definition
- [ ] **Step 5** — Training loop
- [ ] **Step 6** — Evaluation and model saving
- [ ] **Step 7** — Full pipeline script + config
- [ ] **Step 8** — Hyperparameter experiments
- [ ] **Step 9** — Final report and baseline comparison

---

## 🛠 Tech Stack

- **PyTorch** — Neural network implementation
- **scikit-learn** — Preprocessing, splitting, metrics
- **pandas / numpy** — Data manipulation
- **matplotlib / seaborn** — Visualization
- **PyYAML** — Configuration

---

## 📜 License

This project is built for educational purposes and released under the **MIT** License.

---

## 🙏 Acknowledgements

- UCI Machine Learning Repository for the Breast Cancer Wisconsin dataset
- PyTorch and scikit-learn documentation