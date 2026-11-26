# Architecture

This document describes the current implementation in `app.py` and the model-development workflow in `Train, Testing, Saving Models Code.ipynb`.

## System context

```mermaid
flowchart TD
    PERSON[User] --> UI[Streamlit UI]
    UI --> FIELDS[11 selected clinical features]
    FIELDS --> FRAME[Pandas DataFrame]
    FRAME --> ENCODE[Categorical value mapping]
    ENCODE --> SCALE[Saved scaler: model/scaler.pkl]
    SCALE --> ESTIMATOR[Gradient Boosting model: model/model_gbc.pkl]
    ESTIMATOR --> CLASS[Predicted class]
    CLASS --> DISPLAY[CKD / not-CKD label]

    subgraph Training["Offline notebook workflow"]
      DATA[kidney_disease.csv] --> CLEAN[Whitespace cleanup and missing-value imputation]
      CLEAN --> MAP[Categorical mapping]
      MAP --> NORMALIZE[MinMax scaling]
      NORMALIZE --> SMOTE[SMOTE resampling]
      SMOTE --> SPLIT[Train/test split]
      SPLIT --> FIT[Train and compare classifiers]
      FIT --> ARTIFACTS[Export scaler and Gradient Boosting model]
    end

    ARTIFACTS -. saved files .-> SCALE
    ARTIFACTS -. saved files .-> ESTIMATOR
```

## Online inference

The Streamlit application is contained in `app.py`.

1. **Load artifacts:** the app loads `model/scaler.pkl` and `model/model_gbc.pkl` from a path relative to the application file. Streamlit's resource cache avoids reloading these artifacts on each rerun.
2. **Collect input:** the UI collects six numeric fields (`age`, `bp`, `sg`, `al`, `hemo`, `sc`) and five categorical fields (`htn`, `dm`, `cad`, `appet`, `pc`).
3. **Build features:** the values are assembled into a one-row Pandas DataFrame in the feature order used by training.
4. **Encode categories:** the app maps yes/no, good/poor, and normal/abnormal options to the numeric values used by the notebook.
5. **Scale numeric data:** the saved scaler transforms the six numeric fields.
6. **Predict:** the saved Gradient Boosting classifier returns a binary class.
7. **Render output:** Streamlit displays the model's class label with a non-diagnostic warning.

## Offline model development

The notebook performs the model-development tasks:

- Loads the CSV dataset and selects 11 predictor columns and one target column.
- Strips whitespace from object/string columns.
- Imputes missing values with medians or modes.
- Maps selected categorical variables and target labels to numeric values.
- Fits a MinMaxScaler to the numeric feature columns.
- Applies SMOTE to balance the full feature matrix.
- Splits the resampled data into training and test partitions.
- Fits and evaluates multiple classifiers using accuracy, classification reports, and confusion matrices.
- Fits a Gradient Boosting Classifier and saves it alongside the scaler using pickle.

## Important evaluation limitation

The notebook performs scaling and SMOTE before the train/test split. This creates a risk of information leakage and can make the recorded test metrics optimistic. For a more reliable experiment, split the original data first and place imputation, encoding, scaling, and SMOTE inside a pipeline that is fitted only on each training fold. Use stratified cross-validation and reserve a final untouched test set.

The architecture diagram intentionally reflects the current notebook workflow rather than presenting a recommended future pipeline as if it were already implemented.

## Artifact contract

The inference code expects these files:

| Artifact | Purpose |
| --- | --- |
| `model/scaler.pkl` | Fitted scaler used for numeric inputs |
| `model/model_gbc.pkl` | Fitted Gradient Boosting classifier |

The feature names, feature order, category mappings, scaler, and estimator must be kept in sync. If the model is retrained with a different preprocessing process, export and deploy the matching preprocessing artifact and estimator together.

## Operational and safety boundaries

- The app returns a binary model class, not a calibrated probability or clinical risk score.
- It does not provide clinical interpretation, explainability, or a treatment recommendation.
- The project is an educational prototype and has no evidence of external clinical validation in this repository.
- Only load trusted pickle artifacts. Python pickle deserialization is unsafe for untrusted files.
- Do not submit identifiable patient data to a public demo.
