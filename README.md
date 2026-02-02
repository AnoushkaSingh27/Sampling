# Credit Card Fraud Detection using Sampling Techniques

##  Objective
The objective of this project is to understand the importance of sampling techniques in handling highly imbalanced datasets and to analyze how different sampling strategies influence the performance of multiple machine learning models.

---

##  Dataset Description
- **Dataset**: Credit Card Fraud Detection
- **Total Features**: 30
  - `Time`, `Amount`
  - `V1` to `V28` (PCA-transformed features)
- **Target Variable**: `Class`
  - `0` → Legitimate transaction
  - `1` → Fraudulent transaction
- The dataset is **highly imbalanced**, with fraudulent transactions forming a very small percentage.

---

##  Tools & Technologies Used
- Python
- Google Colab
- Pandas, NumPy
- Scikit-learn
- Imbalanced-learn
- Machine Learning Models

---

##  Methodology

### 1. Data Preprocessing
- Loaded dataset using Pandas
- Checked class imbalance
- Split data into training and testing sets using stratified sampling
- Applied feature scaling using `StandardScaler`

---

### 2. Sampling Techniques Applied
The following five sampling strategies were used:

| Sampling Name | Description |
|---------------|------------|
| Sampling1 | Random Oversampling |
| Sampling2 | SMOTE (Synthetic Minority Over-sampling Technique) |
| Sampling3 | Random Undersampling |
| Sampling4 | SMOTE + Tomek Links |
| Sampling5 | Original Imbalanced Dataset |

---

### 3. Machine Learning Models Used
Five different machine learning models were trained and evaluated:

| Model Code | Model Name |
|------------|-----------|
| M1 | Logistic Regression |
| M2 | Decision Tree |
| M3 | Random Forest |
| M4 | Support Vector Machine |
| M5 | Naive Bayes |

---

##  Evaluation Metric
- **Accuracy** was used as the primary evaluation metric to compare model performance under different sampling techniques.

---

##  Results
- Each sampling technique was applied to each model.
- Accuracies were recorded and organized in a comparison table.
- Results clearly show that **sampling techniques significantly influence model performance**.
- No single sampling technique performs best for all models.

