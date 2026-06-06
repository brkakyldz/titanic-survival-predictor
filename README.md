# 🚢 Titanic Survival Prediction - Streamlit Application

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge.svg)](https://titanic-survival-predictor-brkakyldz.streamlit.app/)

> **Application Link:** [Click here](https://titanic-survival-predictor-brkakyldz.streamlit.app/)

A comprehensive Streamlit web application for predicting Titanic passenger survival using machine learning and visualizing key insights from the dataset.

## Features

### 🎯 Prediction Page
- **Interactive Feature Selection**: Users can input passenger information including:
  - Passenger Class (1st, 2nd, or 3rd)
  - Sex (Male/Female)
  - Age (0-100 years)
  - Number of Siblings/Spouses aboard
  - Number of Parents/Children aboard
  - Ticket Fare
  - Port of Embarkation (Cherbourg, Queenstown, Southampton)
  
- **Real-time Predictions**: Get instant survival probability with detailed results
- **Passenger Summary**: View all entered information in a clear table format

### 📊 Analysis & Graphs Page
Five detailed visualizations of the Titanic dataset:

1. **Survival by Passenger Class** - Analyze survival rates across classes
2. **Survival by Sex** - Compare survival between males and females
3. **Survival by Age** - Understand age distribution patterns
4. **Survival by Fare** - Explore the relationship between ticket price and survival
5. **Correlation Heatmap** - View feature relationships and correlations

Plus key metrics:
- Overall survival rate
- Female survival rate
- Male survival rate
- Average passenger age

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install streamlit pandas numpy scikit-learn xgboost joblib seaborn matplotlib pillow
```

### Step 2: Prepare Data
Ensure you have the following structure:
```
titanic-survival-predictor/
├── .vscode/
├── .venv/
├── dataset/
│   └── titanic.csv
├── .gitignore
├── app.py
├── notebook.ipynb
├── README.md
├── requirements.txt
└── xgb_model.pkl
```

## Running the Application

### Start the Streamlit Server
```bash
streamlit run streamlit_app.py
```

### Using the Application

**On Prediction Page:**
1. Select or input passenger features in the left and middle columns
2. Click the "🔮 Predict Survival" button
3. View the prediction results with survival probability
4. See a summary of the entered information

**On Analysis & Graphs Page:**
1. Browse through different tabs to view various visualizations
2. Hover over charts for interactive information
3. View statistical summaries below each chart
4. Check key insights metrics at the bottom

## Model Information

- **Algorithm**: XGBoost Classifier
- **Training Data**: Titanic dataset with 891 passengers
- **Features Used**: Passenger Class, Sex, Age, SibSp, Parch, Fare, Embarked
- **Performance**: Achieves high accuracy on survival prediction

## File Structure

```
streamlit_app.py          # Main Streamlit application
xgb_model.pkl            # Trained XGBoost model (serialized with joblib)
notebook.ipynb           # Original Jupyter notebook with data analysis
dataset/titanic.csv      # Original Titanic dataset
requirements.txt         # Python dependencies
README.md               # This file
```

## Key Technologies

- **Streamlit** - Web application framework
- **Scikit-learn** - Machine learning library for preprocessing
- **XGBoost** - Gradient boosting classifier
- **Pandas** - Data manipulation
- **Seaborn & Matplotlib** - Data visualization
- **Joblib** - Model serialization

## Usage Tips

1. **For Accurate Predictions**: Enter realistic values for passenger information
2. **Probability Interpretation**: 
   - Survival Probability > 50% = Likely to survive
   - Survival Probability < 50% = Unlikely to survive
3. **Analysis Page**: Great for understanding historical patterns in Titanic survival data

## Troubleshooting

**Error: "No such file or directory: 'xgb_model.pkl'"**
- Make sure the model file is in the same directory as app.py

**Error: "No such file or directory: './dataset/titanic.csv'"**
- Ensure the dataset folder exists with titanic.csv inside
