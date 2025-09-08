# Customer Journey Mapping & Analytics using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)


A Python-based analytics project that maps customer journeys through 5 funnel stages (Awareness → Consideration → Purchase → Retention → Advocacy), identifies drop-off points, and uses ML to predict which stage a customer will reach.

## Features

- **Synthetic Data Generator** — Creates realistic survey + product catalog data
- **Data Preprocessing** — Merging, cleaning, encoding, train/test splitting
- **Exploratory Data Analysis** — 8 visualization types (bar, box, pie, scatter, heatmap)
- **ML Classification** — Logistic Regression, Random Forest, Gradient Boosting
- **Summary Dashboard** — Multi-panel overview with KPIs, funnels, and drop-off analysis
- **Jupyter Notebook** — Interactive walkthrough of the entire analysis

## Project Structure

```
customer-journey-ml/
├── run.py                      # Main entry point
├── requirements.txt            # Dependencies
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py               # Constants & column definitions
│   ├── generate_data.py        # Synthetic data generator
│   ├── preprocess.py           # Data cleaning & encoding
│   ├── eda.py                  # Exploratory data analysis plots
│   ├── model.py                # ML model training & evaluation
│   ├── visualize.py            # Dashboard summary charts
│   └── pipeline.py             # End-to-end orchestration
├── notebooks/
│   └── analysis.ipynb          # Interactive Jupyter notebook
├── data/                       # Generated CSV files (auto-created)
└── outputs/                    # Saved plots & charts (auto-created)
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python run.py
```

## Journey Stages

| Stage | Description |
|-------|-------------|
| **Awareness** | Customer discovers the brand |
| **Consideration** | Browses and evaluates products |
| **Purchase** | Completes a transaction |
| **Retention** | Returns for repeat purchases / reviews |
| **Advocacy** | Refers the brand to others |

## Technologies

- Python (pandas, numpy, matplotlib, seaborn, scikit-learn)
- Logistic Regression, Random Forest, Gradient Boosting
- Jupyter Notebooks

## 📊 Model Results

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Logistic Regression | 78.2% | 0.76 |
| Random Forest | 83.5% | 0.82 |
| Gradient Boosting | **85.1%** | **0.84** |

Gradient Boosting achieved the best performance across all 5 funnel stages.

**Most predictive features:** engagement_score, time_since_first_visit, num_sessions, avg_session_duration

## 🔮 Future Work

- [ ] Integrate with CRM data for real customer journeys
- [ ] Add time-series analysis for stage transition timing
- [ ] Deploy as a REST API with FastAPI
- [ ] A/B test intervention strategies for drop-off stages
- [ ] Add SHAP explainability for feature importance

## 🚀 Quick Start

```bash
# Run the full pipeline
python run.py

# Or step by step
python -c "from src.pipeline import run_pipeline; run_pipeline()"
```
