# Troubleshooting Guide

## Common Issues and Solutions

### 1. Model Loading Error in Streamlit

**Error:** `Error loading model: [Errno 2] No such file or directory: '../models/tfidf_vectorizer.pkl'`

**Cause:** The models haven't been trained yet, or you're running from the wrong directory.

**Solution:**

First, ensure models are trained:
```bash
cd smart-expense-categorizer
./setup_and_run.sh
```

Or train manually:
```bash
cd src
python3 model_training.py
cd ..
```

Then run Streamlit from the project root:
```bash
# Make sure you're in the project root directory
cd /path/to/smart-expense-categorizer

# Run the app
streamlit run app.py
```

**Verify models exist:**
```bash
ls -lh models/
# Should show:
# - label_encoder.pkl
# - logistic_model.pkl
# - scaler.pkl
# - tfidf_vectorizer.pkl
# - training_history.pkl
```

### 2. Import Errors

**Error:** `ModuleNotFoundError: No module named 'src.prediction'`

**Solution:**
```bash
# Install dependencies
pip install -r requirements.txt

# Run from project root
cd smart-expense-categorizer
streamlit run app.py
```

### 3. Relative Path Issues

**Error:** Various path-related errors

**Solution:** Always run commands from the project root directory:
```bash
# Correct
cd smart-expense-categorizer
streamlit run app.py

# Incorrect
cd smart-expense-categorizer/src
streamlit run ../app.py  # Don't do this
```

### 4. Python Version Issues

**Error:** Syntax errors or incompatibility issues

**Solution:**
```bash
# Check Python version (should be 3.8+)
python3 --version

# If you have multiple Python versions, use the correct one
python3.9 -m streamlit run app.py
```

### 5. Streamlit Not Found

**Error:** `streamlit: command not found`

**Solution:**
```bash
# Install streamlit
pip3 install streamlit

# Or reinstall all dependencies
pip3 install -r requirements.txt

# Try running with python module syntax
python3 -m streamlit run app.py
```

### 6. Port Already in Use

**Error:** `Address already in use`

**Solution:**
```bash
# Use a different port
streamlit run app.py --server.port=8502

# Or kill the existing process
lsof -ti:8501 | xargs kill -9
```

### 7. Data Files Not Found

**Error:** `FileNotFoundError: data/transaction_dataset.csv`

**Solution:**
```bash
# Generate the dataset
cd src
python3 data_generation.py
cd ..
```

### 8. Prediction Errors

**Error:** Various prediction-related errors

**Solution:**
```bash
# Retrain the model
cd src
python3 data_generation.py
python3 preprocessing.py
python3 feature_engineering.py
python3 model_training.py
cd ..

# Test predictions
cd src
python3 prediction.py
```

### 9. Matplotlib/Seaborn Display Issues

**Error:** Plots not displaying in evaluation

**Solution:**
```bash
# Install required packages
pip3 install matplotlib seaborn plotly

# If on macOS, you might need:
pip3 install matplotlib --upgrade
```

### 10. Permission Denied on Scripts

**Error:** `Permission denied: ./setup_and_run.sh`

**Solution:**
```bash
# Make script executable
chmod +x setup_and_run.sh

# Then run
./setup_and_run.sh
```

## Testing Your Installation

### Quick Test Script

Run this to verify everything works:
```bash
python3 test_app.py
```

Expected output:
```
Current directory: /path/to/smart-expense-categorizer
Model directory exists: True
...
Test Prediction:
  Category: Food
  Confidence: 99.91%
All tests passed!
```

### Manual Verification Checklist

1. **Check project structure:**
```bash
ls -la
# Should see: app.py, src/, data/, models/, notebooks/, etc.
```

2. **Verify dependencies:**
```bash
pip3 list | grep -E "pandas|numpy|scikit-learn|streamlit"
```

3. **Check models:**
```bash
ls models/*.pkl
# Should list 5 .pkl files
```

4. **Test from Python:**
```python
import sys
import os
sys.path.append('src')
from prediction import ExpensePredictor

predictor = ExpensePredictor(model_dir='models')
result = predictor.predict_single("Swiggy Rs 450")
print(result['predicted_category'])  # Should print: Food
```

5. **Run web app:**
```bash
streamlit run app.py
# Should open browser to http://localhost:8501
```

## Getting Help

If issues persist:

1. **Check the README.md** for setup instructions
2. **Review QUICKSTART.md** for step-by-step guide
3. **Ensure you're running from project root** (not from src/)
4. **Verify Python version** is 3.8 or higher
5. **Reinstall dependencies** with `pip3 install -r requirements.txt`
6. **Delete and regenerate models** by running `./setup_and_run.sh`

## Environment-Specific Issues

### macOS
```bash
# If you have permission issues
sudo pip3 install -r requirements.txt

# If matplotlib has backend issues
export MPLBACKEND=TkAgg
```

### Linux
```bash
# Install system dependencies
sudo apt-get install python3-tk

# Fix numpy/scipy issues
pip3 install --upgrade numpy scipy
```

### Windows
```bash
# Use PowerShell or Command Prompt
pip install -r requirements.txt
python -m streamlit run app.py
```

## Complete Reset

If nothing works, start fresh:

```bash
# 1. Clean up
rm -rf models/*.pkl data/*.csv

# 2. Reinstall dependencies
pip3 uninstall -y -r requirements.txt
pip3 install -r requirements.txt

# 3. Regenerate everything
./setup_and_run.sh

# 4. Test
python3 test_app.py

# 5. Run app
streamlit run app.py
```

## Still Having Issues?

Make sure you're following this exact sequence:

```bash
# 1. Navigate to project root
cd /path/to/smart-expense-categorizer

# 2. Verify you're in the right place
pwd  # Should show: .../smart-expense-categorizer
ls   # Should show: app.py, src/, models/, etc.

# 3. Install dependencies
pip3 install -r requirements.txt

# 4. Generate and train (if models don't exist)
if [ ! -f "models/logistic_model.pkl" ]; then
    ./setup_and_run.sh
fi

# 5. Test
python3 test_app.py

# 6. Run app
streamlit run app.py
```

This should resolve 99% of issues!
