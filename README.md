# Loan Approval Prediction 🏦

<p align="center">
  <img src="images/streamlit_app.png" alt="Loan Approval Prediction - Streamlit App" width="70%"/>
</p>

A complete data science project that predicts whether a **loan will be approved or not** from the details of the applicant (income, loan amount, credit history, property area ...).
The project goes through every step: data cleaning, EDA, feature selection, training and comparing 5 machine learning models, hyperparameter tuning, and finally a **Streamlit web app**.

🌐 **Live App:** [loan-approval-prediction-gnnvstunn29jbiydveh5gl.streamlit.app](https://loan-approval-prediction-gnnvstunn29jbiydveh5gl.streamlit.app/)

---

## 🏗️ How It Works

```mermaid
flowchart LR
    A[loan.csv<br/>614 rows] --> B[Data Cleaning<br/>missing values, outliers]
    B --> C[New Features<br/>TotalIncome, Loan_Income_Ratio]
    C --> D[EDA<br/>charts + insights]
    D --> E[Feature Selection<br/>chi-square, correlation]
    E --> F[5 Models<br/>LR, KNN, DT, RF, NB]
    F --> G[GridSearchCV<br/>+ Cross Validation]
    G --> H[model.pkl<br/>scaler.pkl]
    H --> I[Streamlit App<br/>localhost:8501]
```

### 1. Dataset
- **Loan Prediction Problem Dataset** (Kaggle), 614 rows and 13 columns.
- Target column: `Loan_Status` (Y = approved, N = not approved). 68.7% Y and 31.3% N.

### 2. Data Cleaning and Transformation
- Missing values in 7 columns → **mode** for category columns, **median** for LoanAmount.
- `Dependents` had the text value `'3+'` → changed to `3`.
- Outliers in ApplicantIncome, CoapplicantIncome and LoanAmount → **capped with the IQR rule**.
- New features: **TotalIncome** and **Loan_Income_Ratio**.
- Encoding: `map()` for yes/no columns, `get_dummies()` for Property_Area. Scaling with `StandardScaler`.

### 3. Main EDA Findings
- **Credit history decides most of it**: 79.0% approved with a good history, only 7.9% with a bad one.
- **Semiurban** property area has the highest approval rate (76.8%).
- Gender and Self_Employed make almost no difference.

### 4. Models and Results

| Model (tuned) | CV Accuracy | Test Accuracy | Test F1 |
|---|---|---|---|
| Logistic Regression | 0.796 | 0.854 | 0.903 |
| KNN | 0.794 | 0.862 | 0.906 |
| **Decision Tree** ✅ | **0.800** | **0.894** | **0.927** |
| Random Forest | 0.798 | 0.870 | 0.912 |
| Naive Bayes | 0.794 | 0.878 | 0.918 |

**Final model: Decision Tree** (`max_depth=4`, `min_samples_leaf=10`). Expected accuracy on new data is about **80%** (the cross-validation score).

<p align="center">
  <img src="images/decision_tree.png" alt="Branches of the final Decision Tree" width="100%"/>
</p>

The tree asks about **Credit_History** first: with a bad credit history every branch ends in N (Not Approved), whatever the income. With a good credit history, the next question is the loan-to-income ratio (loans bigger than about 37 months of income are rejected).

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11 to 3.14

### Setup
1. Open a terminal in the project folder.
2. Create a virtual environment and activate it:
   ```bash
   python -m venv myenv

   # On Windows
   myenv\Scripts\activate

   # On Mac/Linux
   source myenv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r app/requirements.txt
   ```

### Run the notebook (optional)
Install the extra notebook packages first:
```bash
pip install matplotlib seaborn scipy jupyter
```
Then open `notebook.ipynb` in Jupyter and run all cells. It cleans the data, trains the models, saves the charts in `images/` and saves `model.pkl` and `scaler.pkl` in `app/`.

### Run the Streamlit app
1. Go to the app folder:
   ```bash
   cd app
   ```
2. Start the app:
   ```bash
   streamlit run app.py
   ```
3. Open **http://localhost:8501** in your browser, fill in the form and click **Predict**.

---

## 📁 Project Structure

```text
loan-approval-prediction/
├── README.md                  # Project overview and instructions
├── notebook.ipynb             # Cleaning, EDA, feature selection, models, tuning
├── data/
│   ├── loan.csv               # Original dataset
│   └── loan_clean.csv         # Cleaned and encoded dataset (made by the notebook)
├── app/
│   ├── app.py                 # Streamlit web app
│   ├── model.pkl              # Trained Decision Tree model
│   ├── scaler.pkl             # StandardScaler used in training
│   └── requirements.txt       # Python dependencies
├── images/                    # EDA charts, confusion matrix, app screenshot
└── docs/
    └── Project_Report.docx    # Full project documentation
```
