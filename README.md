# SMART Lender — AI-Powered Loan Eligibility Predictor

SMART Lender is an end-to-end machine learning web application built to automate and optimize the loan approval evaluation process in the banking and financial sector.

Traditional loan processing relies on slow, manual reviews that are prone to delays and human bias. By leveraging predictive analytics and structured database logging, SMART Lender delivers fast, accurate, and consistent creditworthiness assessments in seconds.

---

## 🚀 Key Features

*   **Premium Interactive UI**: A custom-designed warm champagne-gold and cream dashboard showing direct performance charts and Exploratory Data Analysis (EDA).
*   **3-Step Prediction Wizard**: User-friendly multi-step form detailing applicant profiles, background, and financial details with inline validation.
*   **Database Transaction Logging**: Connects to a local SQLite database using Flask-SQLAlchemy to log applicant records, loan structure details, credit history, and prediction statuses.
*   **Cascade-Deletion Logs**: View history logs with options to details-view or delete prediction runs cleanly from the SQLite database.
*   **Five Machine Learning Classifiers**: Evaluated and compared accuracies across Decision Tree, Random Forest, KNN, Gradient Boosting, and XGBoost.
*   **Tuned XGBoost Predictor**: Deployed model hyper-parameterized via `RandomizedSearchCV` (5-fold cross-validation) to reach ~92.6% training and ~80.3% testing accuracies.

---

## 🛠️ Technology Stack

*   **Backend**: Python, Flask, Flask-SQLAlchemy, Gunicorn, SQLite
*   **Machine Learning**: Scikit-Learn, XGBoost, Imbalanced-Learn (SMOTE), Pandas, NumPy
*   **Visualization**: Matplotlib, Seaborn (fivethirtyeight plot styling)
*   **Frontend**: Vanilla HTML5, CSS3 Grid & Flexbox, FontAwesome Icons

---

## 📁 Repository Structure

```text
├── Dataset/
│   └── loan_prediction.csv    # Original Loan Prediction dataset
├── static/
│   ├── css/
│   │   └── style.css          # Premium Custom styling
│   └── images/plots/          # Generated EDA, Confusion Matrix, and Comparison charts
├── templates/
│   ├── layout.html            # Main base template
│   ├── home.html              # Homepage with EDA visualizations
│   ├── predict.html           # 3-step applicant input form
│   ├── submit.html            # Loan approval result card
│   └── history.html           # Prediction logs list
├── app.py                     # Main Flask Application
├── models.py                  # Database Models (SQLAlchemy)
├── train_models.py            # Model training & EDA script
├── tune_xgb.py                # Hyperparameter tuning script
├── rdf.pkl                    # Serialized model + scaler bundle
├── scale1.pkl                 # Serialized StandardScaler
├── metrics.pkl                # Serialized model metrics
├── requirements.txt           # Production Python dependencies
├── Procfile                   # Gunicorn process declaration
├── render.yaml                # Render Blueprint configuration
└── .python-version            # Pinned Python runtime version
```

---

## 🌐 Deploy on Render (Free Public Hosting)

1. Sign in to [Render](https://render.com) with your GitHub account.
2. Click **New +** → **Blueprint** (recommended) and select `kvnvk9955-stack/Smart-Lender`.
   * Or click **New +** → **Web Service**, connect `Smart-Lender`, and Render will use `.python-version`, `requirements.txt`, and `Procfile` automatically.
3. Click **Apply** / **Create Web Service**. Once the build completes, Render provides a public `https://*.onrender.com` URL.

> **Note:** On Render's free tier, the service spins down after 15 minutes of inactivity (taking ~30–60 seconds to wake up on the next visit), and local SQLite data in `smart_lender.db` resets on redeploys/restarts while model metadata re-initializes automatically.

---

## 💻 Local Setup & Installation

### 1. Clone this repository
```bash
git clone https://github.com/kvnvk9955-stack/Smart-Lender.git
cd Smart-Lender
```

### 2. Install required packages
```bash
pip install -r requirements.txt
```

### 3. Run the ML Pipeline (Optional)
To regenerate plots, retrain the models, and serialize the scaler (requires `imbalanced-learn`, `matplotlib`, and `seaborn`):
```bash
pip install imbalanced-learn matplotlib seaborn
python train_models.py
python tune_xgb.py
```

### 4. Start the Application
Run the Flask server:
```bash
python app.py
```
Open your browser and navigate to: **`http://localhost:5001`**

---

## 📊 Exploratory Data Analysis & Modeling Highlights

*   **Handling Class Imbalance**: The raw training labels had significantly higher approved loans. We applied **SMOTE** oversampling to balance approval/rejection distributions.
*   **Scaling**: Handled continuous values (`ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`) and mapped categorical attributes before running `StandardScaler` normalization.
*   **Model Comparison**: Evaluated all model accuracies and plotted performance differences. Tuned XGBoost using randomized parameter searches over 30 iterations.
