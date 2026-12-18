# E-commerce customer churn prediction with XGBoost, Random Forest, SHAP and LIME

A machine learning study that predicts which customers of an online store are likely to stop buying (churn). The Jupyter notebooks clean a 5,630-row Kaggle dataset, balance the classes with SMOTE-Tomek, compare eight classifiers and a Keras neural network, select features with RFECV, tune with GridSearchCV, and explain predictions with SHAP and LIME. It was a four-person university project at FAST-NUCES; this README also explains a data-leakage mistake in it, which is the most useful lesson here for anyone doing similar work.

**Topics:** machine learning · classification · customer churn · XGBoost · Random Forest · scikit-learn · imbalanced-learn · SMOTE · RFECV · GridSearchCV · SHAP · LIME · explainable AI · TensorFlow Keras · pandas · Jupyter

## What the notebooks do

- **EDA:** distributions, correlations and churn rates by feature (`Ecommerce Churn EDA.ipynb`).
- **Preprocessing:** missing values, ordinal encoding, outlier checks, a variance inflation factor (VIF) check for multicollinearity, and SMOTE-Tomek class balancing (`Processing.ipynb`).
- **Model comparison:** Logistic Regression, SVM, Random Forest, KNN, Decision Tree, AdaBoost, XGBoost, Gaussian Naive Bayes and a small Keras network, each scored on accuracy, precision, recall, F1 and a confusion matrix (`Classification_Models_default.ipynb`).
- **Feature selection and tuning:** RFECV, then GridSearchCV with stratified k-fold on Random Forest and XGBoost (`Classification_Models_Feature_Extracted.ipynb`).
- **Explainability:** SHAP and LIME plots for individual customers.

## Pipeline

```mermaid
flowchart LR
  xlsx[("E Commerce Dataset.xlsx<br/>5,630 rows, 20 columns")] --> clean["Clean, encode,<br/>VIF check"]
  clean --> smote["SMOTE-Tomek<br/>on all rows"]
  smote --> csv[("resampled_data.csv")]
  csv --> split["70/30 train/test split"]
  split --> models["8 classifiers + Keras"]
  models --> rfecv["RFECV feature selection"]
  rfecv --> grid["GridSearchCV<br/>Random Forest, XGBoost"]
  grid --> xai["SHAP and LIME"]
  smote -. "leakage: synthetic rows<br/>reach the test set" .-> split
```

## Results recorded in the report

After RFECV feature selection:

| Model | Accuracy |
|---|---:|
| XGBoost | 0.978 |
| Random Forest | 0.977 |
| Decision Tree | 0.943 |
| K Nearest Neighbor | 0.898 |
| AdaBoost | 0.880 |
| Logistic Regression | 0.777 |
| SVM | 0.751 |
| Gaussian Naive Bayes | 0.710 |

## Data leakage: why these scores are too high

`Processing.ipynb` applies SMOTE-Tomek to the **whole** dataset and saves `resampled_data.csv`. The model notebooks then split that file into train and test sets. SMOTE creates synthetic customers by interpolating between real ones, so the test set contains near-copies of training rows. Tree models score very well on those, which is why XGBoost and Random Forest reach about 98%.

The fix is to split first and resample only the training data, for example with an imbalanced-learn pipeline so cross-validation does the same inside each fold:

```python
from imblearn.pipeline import Pipeline
from imblearn.combine import SMOTETomek
from sklearn.model_selection import train_test_split, cross_val_score
from xgboost import XGBClassifier

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)

pipe = Pipeline([("resample", SMOTETomek(random_state=42)),
                 ("model", XGBClassifier())])
print(cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1").mean())
pipe.fit(X_train, y_train)
print(pipe.score(X_test, y_test))   # test set never resampled
```

Expect lower but honest scores. With an imbalanced target, report recall and F1 for the churn class, not only accuracy.

## What the explanations showed

SHAP ranked **tenure** (how long the customer has been with the store) as the most important feature. LIME, run on single customers, also pointed to tenure, coupon use, preferred login device and hours spent on the app. Both are in the report with figures.

## Tech stack

| Area | Tools |
|---|---|
| Data | pandas, NumPy, openpyxl (Excel input) |
| Visualisation | Matplotlib, seaborn, Plotly |
| Modelling | scikit-learn, XGBoost, TensorFlow Keras |
| Imbalanced data | imbalanced-learn (SMOTE-Tomek) |
| Statistics | statsmodels (VIF) |
| Explainability | SHAP, LIME |
| Environment | Jupyter Notebook |

## Run the notebooks

```bash
git clone https://github.com/Muhammad-Hamza-Khan-03/Ecommerce-Company-Customer-Churn-Prediction.git
cd Ecommerce-Company-Customer-Churn-Prediction
pip install pandas numpy openpyxl matplotlib seaborn plotly scikit-learn xgboost imbalanced-learn statsmodels shap lime tensorflow jupyter
jupyter notebook
```

Run them in this order: `Ecommerce Churn EDA.ipynb`, `Processing.ipynb` (writes `resampled_data.csv`), then the two `Classification_Models_*` notebooks.

## Dataset

[E-commerce Customer Churn Analysis and Prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) on Kaggle, included as `E Commerce Dataset.xlsx`. Columns include tenure, preferred login device, city tier, warehouse-to-home distance, payment mode, hours on app, satisfaction score, complaints, coupons used, order count, days since last order and cashback amount.

## Files

```
Ecommerce Churn EDA.ipynb                        exploratory analysis
Processing.ipynb                                 cleaning, encoding, VIF, SMOTE-Tomek
Classification_Models_default.ipynb              8 classifiers + Keras, all features
Classification_Models_Feature_Extracted.ipynb    RFECV, GridSearchCV, SHAP, LIME
E Commerce Dataset.xlsx                          raw data
resampled_data.csv                               balanced data (see the leakage note)
docs/REPORT.md                                   full team report with figures
```

## Team and my role

University project at FAST-NUCES Lahore by Qasim Tahir, Hamza Ahmed, Muhammad Hamza Khan and Shahzaeb Faisal. I worked on preprocessing, the model comparison and the analysis.

## Author

Muhammad Hamza Khan, Full-Stack AI Engineer, Lahore, Pakistan · [Portfolio](https://muhammadhamzakhan.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/muhammadhamzakhan/) · [GitHub](https://github.com/Muhammad-Hamza-Khan-03)
