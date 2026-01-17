# kAIzen: NNUE-Inspired Personalized Japanese Learning

**kAIzen** is a CPU-efficient, personalized Japanese vocabulary trainer that uses a shallow neural network (NNUE-inspired) to predict student success and dynamically adjust question difficulty in real-time.

## Quick Start

### Installation
```
git clone https://github.com/SiddharthaStoic/kAIzen.git
cd kAIzen
pip install -r requirements.txt
```

### Run the Notebooks
Open and run the notebooks top-to-bottom:
- `notebooks/01_data_prep_and_eda.ipynb`
- `notebooks/02_model_training.ipynb`

### Run the App
```
streamlit run app.py
```

## Project Structure
```
kAIzen/
├── data/
│   ├── raw/jmdict-eng-common-3.3.1.json
│   └── processed/items_small.csv
├── models/kaizen_model.pth
├── notebooks/
│   ├── 01_data_prep_and_eda.ipynb
│   └── 02_model_training.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## Key Results
- **Test Accuracy**: 75.3% (vs. 56.2% baseline)
- **ROC-AUC**: 0.825
- **CPU Inference**: < 10 ms per prediction

## Documentation (For Evaluators)
The required rubric components are covered in the notebooks. Suggested mapping:

| Requirement | Location |
|---|---|
| Problem Definition & Objective | `01_data_prep_and_eda.ipynb` (Intro / Problem Statement) |
| Data Understanding & Preparation | `01_data_prep_and_eda.ipynb` (Loading, EDA, Processing) |
| Cleaning / Feature Engineering | `01_data_prep_and_eda.ipynb` (Parsing + Smart Complexity) |
| Model / System Design | `02_model_training.ipynb` (Model section / rationale) |
| Core Implementation | `02_model_training.ipynb` (Training + inference logic) |
| Evaluation & Analysis | `02_model_training.ipynb` (Metrics + plots + limitations) |
| Ethical Considerations | `02_model_training.ipynb` (Bias / data limits / AI-tool usage) |
| Conclusion & Future Scope | `02_model_training.ipynb` (Summary + extensions) |

## Tech Stack
- Data: JMdict-simplified (JSON)
- Model: PyTorch (CPU)
- UI: Streamlit
- Libraries: pandas, NumPy, matplotlib, seaborn

## Dataset
- JMdict-simplified v3.3.1: https://github.com/scriptin/jmdict-simplified

## License
MIT