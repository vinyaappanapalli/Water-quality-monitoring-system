# 💧 Intelligent Water Quality Prediction & Analysis System

A comprehensive, production-ready machine learning application to predict the safety of water samples based on chemical properties. 
Built using Python, Scikit-Learn, and Streamlit.

## 🚀 Features
- **Exploratory Data Analysis (EDA):** Interactive dashboards powered by Plotly.
- **Robust ML Pipeline:** Missing value imputation, scaling, and training across multiple models (Logistic Regression, Random Forest, SVM). 
- **Automated Model Selection:** The system evaluates models on F1-Score and selects the best one automatically.
- **Real-Time Predictions:** A clean, user-friendly UI to manually input water metrics and get instant predictions with probability scores.
- **Batch Processing:** Upload a CSV file of multiple samples and receive batch predictions instantly.

## 📁 Project Structure
```
water_quality_analyzer/
├── data/
│   └── water_potability.csv     # Auto-generated or provided dataset
├── models/
│   ├── best_model.joblib        # Best trained ML model
│   ├── preprocessor.joblib      # Data preprocessor pipeline
│   └── metrics.json             # Model evaluation metrics
├── src/
│   ├── ml_pipeline.py           # End-to-end training script
│   └── utils.py                 # Core helper functions for plotting & data
├── app.py                       # Main Streamlit web application
├── requirements.txt             # Project dependencies
└── README.md
```

## 🛠 Setup Instructions

1. **Clone or Navigate to the Directory:**
   ```bash
   cd water_quality_analyzer
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the Model:**
   This step generates the synthetic dataset (if the Kaggle dataset is not present) and trains the machine learning models.
   ```bash
   python src/ml_pipeline.py
   ```

4. **Run the Application:**
   ```bash
   streamlit run app.py
   ```

Enjoy your intelligent water quality analyzer!
