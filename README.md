# 🕵️‍♂️ Credit Card Fraud Detection: Handling Extreme Class Imbalance

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2C2D72?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-179C5C?style=for-the-badge&logo=xgboost&logoColor=white)

## 📌 Project Overview
Detecting fraudulent credit card transactions is a classic data science challenge, primarily due to **extreme class imbalance**. In this project, I built an end-to-end Machine Learning Pipeline to identify fraudulent transactions from a dataset where frauds account for only **0.17%** of the data. 

The focus of this project was moving beyond "Accuracy" (which is highly deceptive in imbalanced datasets) and optimizing for **Recall** and **F1-Score** using XGBoost.

---

## 📊 The Dataset & Challenges
The dataset contains transactions made by European cardholders in September 2013. 
* **Total Transactions:** 284,807
* **Fraudulent Transactions:** 492 (0.172%)
* **The PCA Challenge:** For privacy reasons, the original features were mathematically transformed using Principal Component Analysis (PCA), resulting in hidden features labeled `V1` through `V28`. 
* **The "Knowns":** Only two features, `Time` and `Amount`, were left in their original, unscaled format.

---

## 🛠️ Methodology & Architecture

### 1. Preprocessing Pipeline
Because the PCA features (`V1-V28`) were already scaled, passing raw `Amount` data (ranging from $0 to $25,000+) would dominate the algorithm. 
* Implemented a `ColumnTransformer` utilizing a **`RobustScaler`** strictly on the `Time` and `Amount` columns to handle extreme outliers without distorting the PCA variables.

### 2. Algorithmic Approach (XGBoost)
To combat the 99.8% to 0.17% class imbalance without synthetically generating data, I used **Gradient Boosting (XGBClassifier)**.
* **Imbalance Correction:** Calculated the exact negative-to-positive class ratio and applied it to the `scale_pos_weight` hyperparameter. This mathematically penalized the model much harder for missing a fraudulent transaction than for misclassifying a normal one.

### 3. Hyperparameter Tuning
* Built an integrated `Pipeline` combining the Preprocessor and the XGBoost Classifier to prevent data leakage.
* Utilized **`GridSearchCV`** with 3-fold cross-validation.
* **Crucial Step:** Instructed the Grid Search to optimize specifically for the **`f1`** scoring metric rather than default accuracy.

---

## 📈 Evaluation & Results
Because a model that simply guesses "Not Fraud" every time would achieve 99.8% accuracy, evaluation was strictly based on the Confusion Matrix and Classification Report.

* **Target Metric (Recall):** Focused heavily on catching the actual frauds (True Positives) while managing the acceptable tradeoff with False Alarms (Precision).
* *Note: The model successfully demonstrated the ability to detect anomalous PCA patterns without relying on human-readable feature context.*

---

## 🚀 How to Run the Project
1. Clone the repository:
   ```bash
   git clone https://github.com/Parth4210/creditCardFraudDetection.git
2. Download the creditcard.csv dataset from Kaggle and place it in the project root.

3. Install dependencies:

  ```bash
  pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```
4. Run the Jupyter Notebook / Colab script to see the EDA and pipeline execution.


***
