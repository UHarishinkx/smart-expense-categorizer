#!/bin/bash

echo "Smart Expense Categorizer - Setup and Training Script"
echo "======================================================"
echo ""

# Check Python version
echo "Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    exit 1
fi

python3 --version
echo ""

# Install dependencies
echo "Installing dependencies..."
pip3 install -q -r requirements.txt
echo "Dependencies installed successfully"
echo ""

# Navigate to src directory
cd src

# Step 1: Generate dataset
echo "Step 1/5: Generating transaction dataset..."
python3 data_generation.py
echo ""

# Step 2: Preprocess data
echo "Step 2/5: Preprocessing data..."
python3 preprocessing.py
echo ""

# Step 3: Feature engineering
echo "Step 3/5: Extracting features..."
python3 feature_engineering.py
echo ""

# Step 4: Train model
echo "Step 4/5: Training model..."
python3 model_training.py
echo ""

# Step 5: Evaluate and create visualizations
echo "Step 5/5: Evaluating model and generating visualizations..."
python3 evaluation.py 2>/dev/null
echo ""

# Go back to root
cd ..

# Display summary
echo "======================================================"
echo "Setup and training completed successfully!"
echo "======================================================"
echo ""
echo "Generated files:"
echo "- data/transaction_dataset.csv"
echo "- data/processed_data.csv"
echo "- models/tfidf_vectorizer.pkl"
echo "- models/logistic_model.pkl"
echo "- models/label_encoder.pkl"
echo "- static/screenshots/*.png"
echo ""
echo "To run the web application:"
echo "  streamlit run app.py"
echo ""
echo "To test predictions:"
echo "  cd src && python3 prediction.py"
echo ""
