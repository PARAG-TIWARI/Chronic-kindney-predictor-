# Chronic Kidney Disease Prediction

A machine-learning demonstration that explores tabular clinical data to classify records as **CKD** or **not CKD**. The repository includes a Streamlit interface, a scikit-learn training/evaluation notebook, a sample dataset, and serialized model artifacts.\n\n**Live demo:** [chronic-kindney-predictor.vercel.app](https://chronic-kindney-predictor.vercel.app)  \n**Source code:** [GitHub repository](https://github.com/PARAG-TIWARI/Chronic-kindney-predictor-)

> **Important medical disclaimer**
>
> This project is an educational machine-learning prototype, not a medical device or diagnostic tool. Its output must not be used to diagnose, rule out, prevent, or treat kidney disease, or to make clinical decisions. Predictions are not a substitute for assessment by a qualified healthcare professional. The model has not been established as clinically validated.

## Project at a glance

| Area | Implementation |
| --- | --- |
| User interface | Streamlit |
| Language | Python |
| Data handling | Pandas, NumPy |
| Machine learning | scikit-learn |
| Model used by the app | Gradient Boosting Classifier |
| Preprocessing artifact | Saved scikit-learn scaler |
| Experiment environment | Jupyter Notebook |
| Data format | CSV |

## What the application does

The Streamlit app collects 11 fields corresponding to selected variables in the dataset:

- **Numeric:** age, blood pressure, urine specific gravity, albumin, hemoglobin, and serum creatinine.
- **Categorical:** hypertension, diabetes, coronary artery disease, appetite, and pus-cell status.

When the user selects **Predict**, the app constructs a one-row Pandas DataFrame, maps the categorical values to numeric representations, scales the six numeric columns using the saved scaler, and passes the resulting feature row to the saved Gradient Boosting model. The interface displays one of two class labels: CKD or not CKD.

The repository also includes a notebook that explores data cleaning, missing-value imputation, categorical encoding, feature scaling, resampling, training multiple classifiers, evaluation, and model serialization. The application loads the saved artifacts from the tracked `model/` directory.

## Architecture

The following diagram describes the flow implemented by the current source files.

```mermaid
flowchart TD
    U[User] --> UI[Streamlit interface - app.py]
    UI --> INPUT[11 clinical input fields]
    INPUT --> DF[Build one-row Pandas DataFrame]
    DF --> ENC[Map categorical values to numeric values]
    ENC --> SCALE[Transform numeric columns with saved scaler]
    SCALE --> MODEL[Saved Gradient Boosting model - model_gbc.pkl]
    MODEL --> PRED[Predicted class]
    PRED --> RESULT[Display CKD / not CKD label]

    subgraph Offline["Offline model development notebook"]
      CSV[kidney_disease.csv] --> CLEAN[Cleaning and missing-value handling]
      CLEAN --> PREP[Encoding and feature scaling]
      PREP --> BAL[SMOTE resampling]
      BAL --> SPLIT[Train/test split]
      SPLIT --> COMPARE[Train and compare classifiers]
      COMPARE --> SAVE[Export model and scaler]
    end

    SAVE -. artifacts .-> SCALE
    SAVE -. artifacts .-> MODEL
```

### Inference flow

1. The user enters the selected clinical variables in the Streamlit form.
2. The application creates a Pandas DataFrame in the model's expected feature order.
3. Categorical fields are mapped to numeric values using the mappings in `app.py`.
4. The saved scaler transforms the numeric fields.
5. The saved Gradient Boosting model predicts a class.
6. Streamlit displays the predicted class label.

### Model-development flow

The notebook reads `kidney_disease.csv`, selects 11 input features plus the classification target, cleans whitespace, fills missing values, maps categorical values, scales numerical columns, applies SMOTE, splits the resulting data, and evaluates several scikit-learn classifiers. It then fits a Gradient Boosting Classifier and serializes the classifier and scaler.

**Evaluation caution:** the notebook applies SMOTE before the train/test split. This can allow information from synthetic resampled observations to influence both partitions and produce optimistic metrics. The notebook's recorded score should therefore be treated as an experimental result, not an unbiased estimate of generalization. A stronger evaluation would split the original data first and put imputation, encoding, scaling, and resampling inside a training-only imbalanced-learn pipeline, with stratified cross-validation and a final untouched test set.

## Repository structure

```text
Chronic-kindney-predictor-/
├── app.py
├── kidney_disease.csv
├── requirements.txt
├── Train, Testing, Saving Models Code.ipynb
├── model/
│   ├── model_gbc.pkl
│   └── scaler.pkl
└── README.md
```

The repository also contains Jupyter checkpoint files under `.ipynb_checkpoints/`; these are editor-generated files and are not required to run the app.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/PARAG-TIWARI/Chronic-kindney-predictor-.git
cd Chronic-kindney-predictor-
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Check the model-artifact path before launching

The committed artifacts are in `model/`, but the current `app.py` source opens files from `models/`. To run the repository without changing the code, create a copy of the committed artifacts in the expected folder.

**Windows PowerShell**

```powershell
New-Item -ItemType Directory -Force models
Copy-Item model\scaler.pkl models\scaler.pkl
Copy-Item model\model_gbc.pkl models\model_gbc.pkl
```

**macOS / Linux**

```bash
mkdir -p models
cp model/scaler.pkl models/scaler.pkl
cp model/model_gbc.pkl models/model_gbc.pkl
```

Alternatively, update the two artifact paths in `app.py` from `models/...` to `model/...`.

### 5. Launch Streamlit

```bash
streamlit run app.py
```

Streamlit will print a local URL, normally:

```text
http://localhost:8501
```

## Additional documentation\n\n- [Architecture notes](docs/architecture.md) — component responsibilities and end-to-end data flow.\n- [Model card](docs/model-card.md) — intended use, data notes, evaluation caveats, and limitations.\n\n## Model inputs

| Feature | Meaning in the project | Input type |
| --- | --- | --- |
| `age` | Patient age in years | Numeric |
| `bp` | Blood pressure | Numeric |
| `sg` | Urine specific gravity | Numeric |
| `al` | Albumin value | Numeric |
| `hemo` | Hemoglobin level | Numeric |
| `sc` | Serum creatinine | Numeric |
| `htn` | Hypertension | Yes / no |
| `dm` | Diabetes mellitus | Yes / no |
| `cad` | Coronary artery disease | Yes / no |
| `appet` | Appetite status | Good / poor |
| `pc` | Pus-cell status | Normal / abnormal |

The app's expected categorical mappings are defined directly in `app.py`. Numeric input ranges and units should be checked against the source dataset and original data dictionary before interpreting any result.

## Experiments and reported results

The notebook compares Logistic Regression, Support Vector Classifier, Random Forest, K-Nearest Neighbors, Decision Tree, Gaussian Naive Bayes, AdaBoost, and Gradient Boosting.

A stored notebook output records **0.99 accuracy** for one Gradient Boosting evaluation run. This is a historical experiment from the notebook, not a reproducible performance guarantee. In particular, SMOTE is applied before the train/test split in the current notebook, so this result may be optimistic. Do not present it as clinical accuracy or evidence of diagnostic reliability.

For credible model evaluation, a future iteration should:

- Split the original dataset before any resampling.
- Fit imputers, encoders, scalers, and SMOTE only on training folds.
- Use stratified cross-validation and an untouched final test set.
- Report sensitivity/recall, specificity, precision, F1, ROC-AUC, PR-AUC, and a confusion matrix with confidence intervals where appropriate.
- Assess calibration, subgroup performance, dataset provenance, and external validation.

## Known implementation notes

- The application currently loads artifacts from `models/`, while the repository stores them in `model/`. Follow the path correction instructions above.
- The notebook uses SMOTE before splitting into train and test sets; this should be revised before making performance claims.
- The saved artifacts are Python pickle files. Only load trusted pickle files; unpickling untrusted files can execute arbitrary code.
- The feature order and categorical mappings in the app must remain consistent with the training notebook. Changing preprocessing requires retraining and exporting compatible artifacts.
- The current app returns a binary class label only; it does not provide a calibrated risk score, explanation, uncertainty estimate, or clinical recommendation.

## Responsible use

This repository is intended for learning and portfolio demonstration. It is not clinically validated, has no demonstrated external validation in this repository, and should not be used with real patient data or to guide care. Do not upload identifiable or sensitive health information to a public demo. Any real-world healthcare use would require appropriate clinical oversight, privacy/security safeguards, rigorous validation, and applicable regulatory review.

## Future improvements

- Make artifact paths configurable and fail gracefully if files are missing.
- Bundle preprocessing and the estimator in a single scikit-learn / imbalanced-learn pipeline.
- Prevent data leakage by moving resampling inside cross-validation.
- Add automated tests for input validation, preprocessing parity, and prediction behavior.
- Add model cards documenting training data, intended use, limitations, and evaluation.
- Improve accessibility and provide clearer non-diagnostic explanatory text in the interface.

## Author

**Parag Tiwari**

- GitHub: [PARAG-TIWARI](https://github.com/PARAG-TIWARI)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
