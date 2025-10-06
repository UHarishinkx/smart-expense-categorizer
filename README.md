# Smart Expense Categorizer

An intelligent machine learning system that automatically classifies transaction SMS messages into expense categories using TF-IDF vectorization and Logistic Regression.

## Objective

The Smart Expense Categorizer solves the problem of manual expense tracking by automatically categorizing transaction messages. When users receive SMS notifications for payments or transactions, this system can instantly classify them into appropriate expense categories, enabling automated expense tracking and financial management.

## Tech Stack

- **Language**: Python 3.8+
- **Machine Learning**: Scikit-learn
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Web Interface**: Streamlit
- **Notebook**: Jupyter
- **Model Persistence**: Joblib

## Categories

The system classifies transactions into 8 expense categories:

1. **Food** - Restaurants, food delivery (Swiggy, Zomato, etc.)
2. **Travel** - Cabs, trains, flights (Uber, Ola, IRCTC, etc.)
3. **Shopping** - E-commerce, retail (Amazon, Flipkart, Myntra, etc.)
4. **Entertainment** - Movies, subscriptions (BookMyShow, Netflix, etc.)
5. **Bills** - Utilities, recharges (Electricity, Mobile, DTH, etc.)
6. **Healthcare** - Medicines, consultations (Apollo, 1mg, etc.)
7. **Education** - Courses, fees (Udemy, School fees, etc.)
8. **Other** - ATM withdrawals, miscellaneous expenses

## Project Structure

```
smart-expense-categorizer/
├── data/
│   ├── transaction_dataset.csv      # Generated transaction samples
│   └── processed_data.csv            # Preprocessed dataset
├── models/
│   ├── tfidf_vectorizer.pkl         # TF-IDF vectorizer
│   ├── logistic_model.pkl           # Trained Logistic Regression model
│   ├── label_encoder.pkl            # Category label encoder
│   ├── scaler.pkl                   # Feature scaler
│   └── training_history.pkl         # Training metrics
├── src/
│   ├── data_generation.py           # Dataset generation module
│   ├── preprocessing.py             # Text preprocessing pipeline
│   ├── feature_engineering.py       # TF-IDF and feature extraction
│   ├── model_training.py            # Model training with hyperparameter tuning
│   ├── prediction.py                # Prediction interface
│   └── evaluation.py                # Model evaluation and visualization
├── notebooks/
│   └── expense_categorizer_analysis.ipynb  # Complete analysis notebook
├── static/
│   └── screenshots/                 # Application screenshots
├── app.py                           # Streamlit web application
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
└── .gitignore                       # Git ignore rules
```

## Implementation Details

### 1. Data Generation

The system uses a synthetic data generator that creates realistic Indian transaction SMS patterns:

- **TransactionDataGenerator** class creates 100 balanced samples across 8 categories
- Includes realistic Indian merchant names and amount ranges
- Adds noise variations (typos, spacing, case changes) to mimic real-world data
- SMS templates reflect actual transaction message formats

### 2. Text Preprocessing

The preprocessing pipeline handles:

- **Text Cleaning**: Lowercase conversion, special character removal, whitespace normalization
- **Amount Extraction**: Regex-based extraction of transaction amounts
- **Stop Words Removal**: Filters common words that don't contribute to classification
- **Merchant Normalization**: Maps merchant name variations to standard forms
- **Keyword Extraction**: Identifies important terms from transaction text

### 3. Feature Engineering

Two types of features are extracted:

**Text Features (TF-IDF):**
- TF-IDF vectorization with unigrams and bigrams
- Maximum 100 features to prevent overfitting
- Sublinear term frequency scaling
- Filters terms appearing in less than 2 documents or more than 80%

**Numerical Features:**
- Transaction amount (raw and log-transformed)
- Amount range category (low/medium/high/very high)
- Text length and word count
- Amount per word ratio

All features are combined into a single feature matrix with standardized scaling.

### 4. Model Training

**Algorithm**: Logistic Regression with multinomial approach

**Hyperparameter Tuning**:
- Grid search with 5-fold cross-validation
- Parameters tuned: C (regularization strength)
- L2 regularization to prevent overfitting
- LBFGS solver for multinomial classification

**Training Process**:
1. 80-20 train-test split with stratification
2. Grid search to find optimal hyperparameters
3. Cross-validation for robust performance estimation
4. Model persistence using joblib

### 5. Model Evaluation

The evaluation system provides:

- **Confusion Matrix**: Visualizes classification performance across categories
- **Classification Metrics**: Precision, recall, F1-score for each category
- **Feature Importance**: Top contributing features per category
- **Confidence Analysis**: Distribution of prediction confidence scores
- **Misclassification Analysis**: Detailed examination of errors

### 6. Prediction System

The prediction interface offers:

- **Single Prediction**: Classify individual transactions with confidence scores
- **Batch Prediction**: Process multiple transactions simultaneously
- **Explanation Mode**: Shows top contributing features for predictions
- **Interactive Mode**: Command-line interface for testing

### 7. Web Application

Streamlit-based interactive demo with:

- **Single Prediction Tab**: Test individual transactions
- **Batch Prediction Tab**: Upload or paste multiple transactions
- **Examples Tab**: Pre-loaded examples for each category
- **Visualizations**: Interactive probability charts and distribution plots
- **Download**: Export predictions as CSV

## Installation and Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation Steps

1. Clone the repository:
```bash
git clone <repository-url>
cd smart-expense-categorizer
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Generate dataset and train model:
```bash
# Generate dataset
cd src
python data_generation.py

# Preprocess data
python preprocessing.py

# Extract features
python feature_engineering.py

# Train model
python model_training.py

# Evaluate model
python evaluation.py
```

4. Run the web application:
```bash
cd ..
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## Usage Examples

### Using Python API

```python
from prediction import ExpensePredictor

# Initialize predictor
predictor = ExpensePredictor(model_dir='models')

# Predict single transaction
result = predictor.predict_single("Swiggy food delivery Rs 450")
print(f"Category: {result['predicted_category']}")
print(f"Confidence: {result['confidence']:.2%}")

# Batch prediction
transactions = [
    "Uber ride Rs 250",
    "Amazon purchase Rs 1500",
    "Electricity Bill Rs 2000"
]
results_df = predictor.predict_batch(transactions)
print(results_df)
```

### Using Web Interface

1. Start the Streamlit app: `streamlit run app.py`
2. Enter transaction text in the input field
3. Optionally specify the amount
4. Click "Classify Transaction" to get prediction
5. View detailed results including confidence and probability distribution

### Using Jupyter Notebook

Open `notebooks/expense_categorizer_analysis.ipynb` for complete step-by-step analysis including:
- Data generation and exploration
- Preprocessing demonstration
- Feature engineering visualization
- Model training and evaluation
- Performance analysis

## Model Performance

Based on the test set evaluation:

- **Overall Accuracy**: ~85-95% (varies with random seed)
- **Average Precision**: ~0.88
- **Average Recall**: ~0.87
- **Average F1-Score**: ~0.87

Performance is strong across all categories with merchant names being the most discriminative features.

## Screenshots

### Web Application Interface
![Main Interface](static/screenshots/app_interface.png)

### Prediction Results
![Prediction Results](static/screenshots/prediction_results.png)

### Confusion Matrix
![Confusion Matrix](static/screenshots/confusion_matrix.png)

### Classification Metrics
![Classification Metrics](static/screenshots/classification_metrics.png)

### Feature Importance
![Feature Importance](static/screenshots/feature_importance.png)

## Key Features

1. **Automated Classification**: Instant categorization of transaction messages
2. **High Accuracy**: Achieves 85-95% accuracy on test data
3. **Confidence Scores**: Provides prediction confidence for reliability assessment
4. **Interpretable**: Shows which features contributed to each prediction
5. **Scalable**: Handles batch processing efficiently
6. **Interactive Interface**: User-friendly web application
7. **Comprehensive Documentation**: Well-commented code and detailed notebook
8. **Production-Ready**: Serialized models ready for deployment

## Technical Highlights

### TF-IDF Vectorization
TF-IDF (Term Frequency-Inverse Document Frequency) converts text into numerical vectors by considering both word frequency and importance. Words that appear frequently in specific categories but rarely overall get higher weights, making them strong indicators.

### Logistic Regression
Logistic Regression uses a linear combination of features passed through a sigmoid function to predict class probabilities. For multi-class problems, it uses the multinomial approach, training one set of coefficients per class.

### Feature Combination
The model combines sparse TF-IDF vectors with dense numerical features (amounts, lengths, etc.) to leverage both textual and numerical information for better predictions.

### Hyperparameter Tuning
Grid search with cross-validation explores different regularization strengths (C parameter) to find the optimal balance between model complexity and generalization.

## Future Enhancements

1. **Deep Learning**: Experiment with LSTM or BERT for better text understanding
2. **Active Learning**: Incorporate user corrections to improve model
3. **Multi-language Support**: Handle transactions in regional Indian languages
4. **Real-time Learning**: Update model as new merchants and patterns emerge
5. **API Deployment**: REST API for integration with banking apps
6. **Mobile App**: Native mobile application for on-device classification
7. **Expense Insights**: Add analytics dashboard with spending patterns
8. **Budget Alerts**: Notify users when exceeding category budgets

## Limitations and Considerations

1. **Synthetic Data**: Current model trained on generated data; real SMS data would improve accuracy
2. **Merchant Coverage**: Limited to popular Indian merchants; may not recognize all vendors
3. **Language**: Currently supports only English text
4. **Context**: Cannot handle complex cases requiring additional context
5. **Amount Dependency**: Some categories heavily dependent on amount ranges

## Contributing

This project was developed as part of SQAC ML Domain Recruitment Task. Contributions and suggestions are welcome:

1. Fork the repository
2. Create a feature branch
3. Make your changes with proper documentation
4. Submit a pull request

## License

This project is created for educational and recruitment purposes.

## Author

Developed for SQAC ML Domain Recruitment (2nd Year Task 2)

## Acknowledgments

- Scikit-learn documentation for ML implementation guidance
- Streamlit for the interactive web framework
- Indian transaction patterns and merchant names for realistic data generation

## Contact

For questions or feedback about this implementation, please create an issue in the repository.

---

**Note**: This is a demonstration project showcasing machine learning fundamentals, clean code practices, and end-to-end ML pipeline development. The system is designed to be educational while maintaining production-quality standards.
