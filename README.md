# Heart Disease Prediction Using Machine Learning

## Project Overview

This project applies supervised machine learning to predict the presence
of heart disease from patient health-related information. It is a binary
classification problem in which the target variable,
`heart_disease_present`, indicates whether heart disease is present.

The project is developed in Jupyter Notebook and demonstrates an
end-to-end machine learning workflow: combining patient feature and
label files, data quality checks, exploratory data analysis,
preprocessing, model training, model comparison, cross-validation, model
selection, evaluation, feature interpretation, and sample prediction.

**Important:** This is an educational machine learning project. It is
not a medical diagnostic system and must not be used to make clinical or
treatment decisions.

## Project Objectives

-   Combine patient features and target labels using a common patient
    identifier.
-   Understand the structure and quality of the patient dataset.
-   Explore numerical and categorical health-related features.
-   Prepare data for machine learning.
-   Train and compare multiple classification algorithms.
-   Use stratified cross-validation to assess model reliability.
-   Select a candidate model with priority given to recall.
-   Evaluate the selected model on a held-out test set.
-   Interpret influential features where supported by the selected
    model.
-   Demonstrate a prediction using a sample patient record.

## Dataset Description

The notebook expects two CSV files:

### 1. `values.csv`

Contains patient identifiers and health-related predictor features.

### 2. `labels.csv`

Contains: - `patient_id` -- identifier used to match the patient with
the feature record. - `heart_disease_present` -- binary target label.

The target is interpreted as: - `0` -- No heart disease. - `1` -- Heart
disease present.

The notebook merges the two files using `patient_id` with an inner join
and checks whether all patient records match.

**Dataset setup:** The notebook currently contains hard-coded local
Windows paths for `values.csv` and `labels.csv`. Before running it on
another computer, update those two `pd.read_csv(...)` paths in the
dataset-loading cell. For example, if both files are in the same folder
as the notebook:

``` python
values = pd.read_csv("values.csv")
labels = pd.read_csv("labels.csv")
```

Keep both CSV files together in the project folder, or change the paths
to their actual locations.

## Project Workflow

### 1. Import Libraries

The notebook imports libraries for data manipulation, visualisation,
preprocessing, model training, and evaluation.

### 2. Load and Merge the Datasets

-   Load `values.csv` and `labels.csv`.
-   Check that both files contain `patient_id`.
-   Check that `labels.csv` contains `heart_disease_present`.
-   Merge the files using `patient_id`.
-   Review the merged dataset size and target distribution.
-   Check for duplicate patient identifiers.

### 3. Data Understanding and Quality Checks

The notebook examines: - Dataset dimensions and column data types. -
Descriptive statistics. - Missing values. - Duplicate rows. - Target
class percentages.

### 4. Exploratory Data Analysis (EDA)

The notebook uses charts to explore: - Distribution of the heart disease
target classes. - Distributions of numerical features. - Correlations
among numerical variables. - Selected numerical features by heart
disease status. - Selected categorical features by heart disease status.

Examples of explored numerical features include age, resting blood
pressure, serum cholesterol, maximum heart rate achieved, and ST
depression (`oldpeak_eq_st_depression`), when those columns are present.

Examples of explored categorical features include thal, chest pain type,
sex, and exercise-induced angina, when those columns are present.

### 5. Feature Preparation and Preprocessing

-   `patient_id` is removed from the predictors because it is an
    identifier, not a health measurement.
-   `heart_disease_present` is used as the target.
-   Numerical and categorical columns are identified separately.
-   Numerical columns use median imputation followed by standard
    scaling.
-   Categorical columns use most-frequent imputation followed by one-hot
    encoding.
-   `OneHotEncoder(handle_unknown="ignore")` allows the pipeline to
    handle categories that were not present during training.

Preprocessing is included in Scikit-learn pipelines so that
transformations are fitted within the training process.

### 6. Train-Test Split

The notebook uses a stratified train-test split: - 80% training data. -
20% test data. - `random_state=42` for reproducibility.

Stratification helps preserve the target class proportions in both
subsets.

### 7. Machine Learning Models

The notebook prepares and compares ten classification algorithms:

1.  Logistic Regression
2.  Decision Tree
3.  Random Forest
4.  Extra Trees
5.  Gradient Boosting
6.  AdaBoost
7.  Bagging
8.  K-Nearest Neighbors (KNN)
9.  Support Vector Machine (SVM)
10. Neural Network (MLP Classifier)

Class weighting is used in selected algorithms to help address possible
class imbalance. All models use the shared preprocessing pipeline.

### 8. Model Training and Test-Set Comparison

Each pipeline is fitted on the training data and evaluated on the test
data. The notebook reports:

  -----------------------------------------------------------------------
  Metric                              Meaning
  ----------------------------------- -----------------------------------
  Accuracy                            Overall proportion of correct
                                      predictions.

  Balanced Accuracy                   Average recall across the classes.

  Precision                           Proportion of predicted positive
                                      cases that are actually positive.

  Recall / Sensitivity                Proportion of actual positive cases
                                      correctly identified.

  Specificity                         Proportion of actual negative cases
                                      correctly identified.

  F1 Score                            Harmonic mean of precision and
                                      recall.

  ROC AUC                             Measures the model's ability to
                                      rank positive cases above negative
                                      cases.

  PR AUC                              Summarises precision-recall
                                      performance.
  -----------------------------------------------------------------------

The comparison table is sorted primarily by recall/sensitivity, followed
by ROC AUC and F1 score.

### 9. Stratified Cross-Validation

The notebook performs five-fold stratified cross-validation on the
training data.

It calculates: - Mean cross-validation recall. - Mean cross-validation
ROC AUC. - Mean cross-validation F1 score. - Mean cross-validation
accuracy. - Standard deviation of cross-validation recall.

This helps assess how consistently each model performs across different
training folds.

### 10. Model Selection

The candidate model is selected using the cross-validation results: 1.
Highest mean cross-validation recall. 2. Mean ROC AUC as the first
tie-breaker. 3. Mean F1 score as the next tie-breaker.

The selected model is then evaluated on the held-out test set. The
notebook's selection is intended for educational comparison and is not
evidence of clinical suitability.

### 11. Detailed Evaluation

The selected model is evaluated using: - Classification report. -
Confusion matrix. - Test-set prediction metrics.

The confusion matrix helps show true positives, true negatives, false
positives, and false negatives.

### 12. Model Comparison Visualisation

A bar chart compares test-set accuracy, precision, recall/sensitivity,
F1 score, and ROC AUC across the trained models.

### 13. Feature Importance and Interpretation

The notebook attempts to show the top 15 influential features: -
Tree-based models use `feature_importances_`. - Models with coefficients
use the absolute coefficient values. - If the selected model does not
expose either attribute, the notebook reports that direct feature
importance is unavailable.

These values describe model behaviour; they do not prove that a feature
causes heart disease.

### 14. Sample Prediction

The notebook takes one patient record from the test set and uses the
selected model to: - Predict the class. - Calculate the predicted
probability of heart disease.

The output is an example of how the trained pipeline can generate a
prediction. It is not a clinical assessment.

### 15. Hospital Suggestions

The notebook provides general suggestions, including: - Use predictions
only as decision-support information alongside clinical assessment. -
Prioritise timely clinical review when symptoms or risk factors are
concerning. - Encourage appropriate monitoring and healthy lifestyle
practices. - Arrange follow-up where clinically appropriate. - Protect
patient information and restrict access to authorised staff. - Validate
the model using larger, representative, independent datasets. - Monitor
performance and review false-negative predictions with clinicians.

### 16. Challenges Faced

The notebook documents challenges and techniques including: - Merging
two CSV files using `patient_id`. - Excluding the patient identifier
from model training. - Handling numerical and categorical features. -
Handling possible missing values through imputation. - Working with a
small dataset. - Checking possible class imbalance. - Comparing models
using multiple metrics. - Giving attention to recall because
false-negative predictions can be important in a healthcare context.

### 17. Final Summary and Conclusion

The notebook summarises the number of patient records, input features,
models compared, selected model, and its test-set metrics. The
conclusion reviews the data preparation, model development, comparison,
evaluation, and interpretation workflow.

## Technologies and Libraries Used

-   Python
-   Jupyter Notebook
-   NumPy
-   Pandas
-   Matplotlib
-   Seaborn
-   Scikit-learn

## Installation

Install the required packages:

``` bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

## How to Run the Project

1.  Download or clone this repository.

2.  Place `values.csv` and `labels.csv` in the project folder.

3.  Open `Heart_Disease_Prediction_final_project(2).ipynb`.

4.  Update the two CSV file paths in the dataset-loading cell.

5.  Install the required Python libraries.

6.  Start Jupyter Notebook:

    ``` bash
    jupyter notebook
    ```

7.  Run the notebook cells in order, from the beginning to the
    conclusion.

8.  Review the EDA charts, model comparison table, cross-validation
    results, confusion matrix, feature importance, and final summary.

## Suggested Repository Structure

``` text
Heart-Disease-Prediction/
│
├── Heart_Disease_Prediction_final_project(2).ipynb
├── values.csv
├── labels.csv
└── README.md
```

Only share the CSV files publicly if their licence and privacy terms
allow it. Do not upload identifiable or confidential patient information
to a public repository.

## Important Limitations

-   This is an educational project, not a clinically validated medical
    device.
-   The dataset may be small and may not represent the wider patient
    population.
-   Performance on the test set does not guarantee performance on new
    patients or in another hospital.
-   Recall is prioritised during cross-validation model selection, but
    false negatives and false positives both require careful clinical
    interpretation.
-   Feature importance and model predictions do not establish medical
    causation.
-   Independent external validation, bias assessment, privacy
    safeguards, and clinical oversight are required before any
    real-world use.

## Conclusion

The Heart Disease Prediction project demonstrates an end-to-end machine
learning workflow using patient health-related data. It combines two
source files, explores and preprocesses the data, trains ten
classification models, compares their performance, performs five-fold
stratified cross-validation, selects a candidate model with priority
given to recall, and evaluates it on a held-out test set.

The project provides practical experience in data preprocessing,
exploratory analysis, classification, model evaluation, and
interpretation. Its results should be treated as educational findings
only and must not replace professional medical assessment.
