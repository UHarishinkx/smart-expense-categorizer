# Quick Start Guide

## Prerequisites

- Python 3.8 or higher
- pip package manager

## Installation

**IMPORTANT:** Always run commands from the project root directory!

1. Navigate to project directory:
```bash
cd smart-expense-categorizer
```

2. Install dependencies:
```bash
pip3 install -r requirements.txt
```

## Option 1: Automated Setup (Recommended)

Run the automated setup script:
```bash
./setup_and_run.sh
```

This will:
- Generate the dataset
- Preprocess data
- Train the model
- Create evaluation visualizations

## Option 2: Manual Setup

Run each step individually:

```bash
cd src

# Generate dataset
python3 data_generation.py

# Preprocess data
python3 preprocessing.py

# Extract features
python3 feature_engineering.py

# Train model
python3 model_training.py

# Evaluate model
python3 evaluation.py

cd ..
```

## Running the Application

### Web Interface (Streamlit)

**Make sure you're in the project root directory!**

```bash
# Verify you're in the right directory
pwd  # Should show: .../smart-expense-categorizer

# Run the app
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

**Troubleshooting:** If you get a "model not found" error, ensure models are trained:
```bash
./setup_and_run.sh
```

### Python API

**Quick test (from project root):**
```bash
python3 test_app.py
```

**Or use in your Python script:**
```python
import os
import sys
sys.path.append('src')

from prediction import ExpensePredictor

# Use absolute path
current_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(current_dir, 'models')

predictor = ExpensePredictor(model_dir=model_dir)
result = predictor.predict_single("Swiggy food delivery Rs 450")
print(result['predicted_category'])  # Food
print(result['confidence'])           # 0.95
```

### Jupyter Notebook
```bash
jupyter notebook notebooks/expense_categorizer_analysis.ipynb
```

## Testing Predictions

```bash
cd src
python3 prediction.py
```

This will run batch predictions on sample transactions and display detailed results.

## Project Structure

```
smart-expense-categorizer/
├── data/                    # Generated datasets
├── models/                  # Trained models
├── src/                     # Source code
├── notebooks/               # Jupyter analysis
├── static/screenshots/      # Visualizations
└── app.py                   # Web application
```

## Viewing Results

After training, check:
- `static/screenshots/confusion_matrix.png` - Model confusion matrix
- `static/screenshots/classification_metrics.png` - Precision/Recall/F1
- `static/screenshots/feature_importance.png` - Top features
- `static/screenshots/confidence_distribution.png` - Prediction confidence

## Common Commands

```bash
# Run web app
streamlit run app.py

# Test predictions
cd src && python3 prediction.py

# Retrain model
cd src && python3 model_training.py

# View notebook
jupyter notebook notebooks/expense_categorizer_analysis.ipynb
```

## Expected Performance

- Accuracy: 70-90%
- Categories: 8 expense types
- Dataset: 99 samples
- Features: 101 (95 TF-IDF + 6 numerical)

## Troubleshooting

If you encounter errors:

1. Ensure Python 3.8+ is installed
2. Install all dependencies: `pip install -r requirements.txt`
3. Run from project root directory
4. Check that models directory exists and contains .pkl files

For missing models, run:
```bash
cd src && python3 model_training.py
```
