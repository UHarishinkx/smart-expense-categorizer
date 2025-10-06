# How to Run the Smart Expense Categorizer

## Quick Start (3 Steps)

### Step 1: Navigate to Project
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
```

### Step 2: Ensure Models Are Trained
```bash
# Check if models exist
ls models/*.pkl

# If models don't exist or you see an error, run:
./setup_and_run.sh
```

### Step 3: Run the Application
```bash
streamlit run app.py
```

Open your browser to: http://localhost:8501

---

## Detailed Instructions

### If Models Already Exist

Models are already trained! Just run:
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
streamlit run app.py
```

### If You Need to Retrain Models

```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
./setup_and_run.sh
```

This will:
1. Generate the dataset (99 samples)
2. Preprocess the data
3. Extract features using TF-IDF
4. Train the Logistic Regression model
5. Evaluate and create visualizations

### Testing the Installation

```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
python3 test_app.py
```

Expected output:
```
Current directory: /Users/harishu/Desktop/sqac/smart-expense-categorizer
Model directory exists: True
...
Test Prediction:
  Category: Food
  Confidence: 99.91%
All tests passed!
```

---

## Different Ways to Use the Project

### 1. Web Application (Recommended)
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
streamlit run app.py
```
- Interactive interface
- Single and batch predictions
- Visualizations
- Example transactions

### 2. Command Line Predictions
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer/src
python3 prediction.py
```
- Batch prediction demo
- Detailed explanations
- Feature contributions

### 3. Jupyter Notebook Analysis
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
jupyter notebook notebooks/expense_categorizer_analysis.ipynb
```
- Complete ML pipeline walkthrough
- Step-by-step analysis
- Visualizations and metrics

### 4. Python Script/API
```python
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
python3 test_app.py
```
Or create your own script following the test_app.py pattern.

---

## Common Issues and Solutions

### Issue 1: "Model not found" error

**Solution:**
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
./setup_and_run.sh
```

### Issue 2: Import errors

**Solution:**
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
pip3 install -r requirements.txt
```

### Issue 3: Wrong directory

**Always run from project root!**
```bash
# Correct
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
streamlit run app.py

# Wrong - don't do this
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer/src
streamlit run ../app.py
```

### Issue 4: Port already in use

**Solution:**
```bash
# Use different port
streamlit run app.py --server.port=8502

# Or kill existing process
lsof -ti:8501 | xargs kill -9
streamlit run app.py
```

---

## Project Files Overview

```
smart-expense-categorizer/
├── app.py                    # Streamlit web application (RUN THIS)
├── test_app.py               # Quick test script
├── setup_and_run.sh          # Automated setup (RUN IF NO MODELS)
├── src/                      # Source code modules
├── models/                   # Trained models (5 .pkl files)
├── data/                     # Generated datasets
├── static/screenshots/       # Evaluation visualizations
├── notebooks/                # Jupyter analysis
└── documentation files       # README, guides, etc.
```

---

## What Each File Does

- **app.py**: Main web application (Streamlit interface)
- **test_app.py**: Tests if everything is set up correctly
- **setup_and_run.sh**: Generates data and trains model
- **src/data_generation.py**: Creates transaction dataset
- **src/preprocessing.py**: Cleans and processes text
- **src/feature_engineering.py**: Extracts TF-IDF features
- **src/model_training.py**: Trains Logistic Regression
- **src/evaluation.py**: Creates evaluation metrics
- **src/prediction.py**: Makes predictions on new data

---

## Typical Workflow

### First Time Setup
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
pip3 install -r requirements.txt
./setup_and_run.sh
python3 test_app.py
streamlit run app.py
```

### Daily Use
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
streamlit run app.py
```

### Retrain Model
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
./setup_and_run.sh
```

---

## For SQAC Reviewers

### To run the demo:
```bash
cd smart-expense-categorizer
streamlit run app.py
```

### To view code analysis:
```bash
jupyter notebook notebooks/expense_categorizer_analysis.ipynb
```

### To test predictions:
```bash
python3 test_app.py
```

### To regenerate everything:
```bash
./setup_and_run.sh
```

---

## Verification Checklist

Before running, verify:
- [ ] You're in the project root directory
- [ ] Python 3.8+ is installed (`python3 --version`)
- [ ] Dependencies are installed (`pip3 list | grep streamlit`)
- [ ] Models exist (`ls models/*.pkl` shows 5 files)
- [ ] Data exists (`ls data/*.csv` shows 2 files)

If any check fails:
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer
pip3 install -r requirements.txt
./setup_and_run.sh
```

---

## Success Indicators

When everything works:
1. `test_app.py` shows "All tests passed!"
2. `streamlit run app.py` opens browser automatically
3. Web app shows "Smart Expense Categorizer" title
4. Can classify "Swiggy Rs 450" as "Food" category
5. Confidence scores display correctly

---

## Need Help?

1. Read TROUBLESHOOTING.md for detailed solutions
2. Check QUICKSTART.md for step-by-step guide
3. Review README.md for full documentation
4. Run `python3 test_app.py` to diagnose issues

---

## One-Line Commands

**Run app:**
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer && streamlit run app.py
```

**Test setup:**
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer && python3 test_app.py
```

**Retrain all:**
```bash
cd /Users/harishu/Desktop/sqac/smart-expense-categorizer && ./setup_and_run.sh
```

---

That's it! The project is ready to use.
