# Breast Cancer Classification with Logistic Regression

This project demonstrates how to build and evaluate a **logistic regression** classifier on the **Breast Cancer Wisconsin Diagnostic** dataset using **scikit-learn**. We preprocess the data, train a model, and assess its performance with a confusion matrix and ROC curve.

## Tools & Libraries

- 🐍 Python (Pandas, NumPy)
- ⚙️ Scikit-learn for model training and evaluation
- 📊 Matplotlib for visualisations

## Methodology

1. **Dataset**: Loaded the Breast Cancer dataset from scikit-learn, containing 30 numeric features about cell nuclei and a target label (malignant vs. benign).
2. **Preprocessing**: Standardized features using `StandardScaler` and split the data into training and test sets.
3. **Model**: Trained a Logistic Regression classifier with default parameters (max_iter=10000).
4. **Evaluation**: Computed predictions on the test set, generated a confusion matrix, and plotted the ROC curve with AUC.

## Key Results

- Accuracy, precision, recall, and F1-score across classes can be found in the classification report.
- The AUC (Area Under the ROC Curve) is 1.00, indicating strong discriminative ability.

## Visualisations

![Confusion Matrix](images/confusion_matrix.png)

![ROC Curve](images/roc_curve.png)

## Usage

Run the analysis script to reproduce results:

```bash
python analysis.py
```

The script will read `breast_cancer.csv`, train the model, and save outputs to the `images` folder.

## Insights

The logistic regression model achieved high accuracy in distinguishing malignant and benign tumors. The ROC curve shows a high area under the curve, indicating the model's strong ability to separate the two classes. These results suggest that simple linear models can be effective for this diagnostic task.
