"""
Prediction Module
Provides interface for making predictions on new transactions
"""

import pandas as pd
import numpy as np
import joblib
import os
from preprocessing import TextPreprocessor
from feature_engineering import FeatureEngineer

class ExpensePredictor:
    """
    Complete prediction pipeline for new transactions
    Loads trained model and makes predictions with confidence scores
    """

    def __init__(self, model_dir='../models'):
        """
        Initialize predictor and load all components

        Parameters:
        model_dir (str): Directory containing saved model components
        """
        self.model_dir = model_dir
        self.model = None
        self.preprocessor = None
        self.feature_engineer = None

        # Load all components
        self._load_components()

    def _load_components(self):
        """
        Load all required components for prediction
        """
        print("Loading model components...")

        # Load preprocessor
        self.preprocessor = TextPreprocessor()

        # Load feature engineer and its components
        self.feature_engineer = FeatureEngineer()
        self.feature_engineer.load_components(self.model_dir)

        # Load trained model
        model_path = os.path.join(self.model_dir, 'logistic_model.pkl')
        self.model = joblib.load(model_path)

        print("All components loaded successfully")

    def predict_single(self, transaction_text, amount=None):
        """
        Predict category for a single transaction

        Parameters:
        transaction_text (str): Transaction text (e.g., "Swiggy 250")
        amount (float): Transaction amount (optional, will be extracted if not provided)

        Returns:
        dict: Prediction results with category, confidence, and probabilities
        """
        # Create DataFrame with single row
        if amount is None:
            # Extract amount from text
            amount = self.preprocessor.extract_amount(transaction_text)

        df = pd.DataFrame({
            'text': [transaction_text],
            'amount': [amount]
        })

        # Preprocess
        df_processed = self.preprocessor.preprocess_dataset(df)

        # Extract features
        X = self.feature_engineer.transform_features(df_processed)

        # Make prediction
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]

        # Get category name
        category = self.feature_engineer.label_encoder.inverse_transform([prediction])[0]

        # Get confidence score
        confidence = probabilities[prediction]

        # Get all category probabilities
        all_categories = self.feature_engineer.label_encoder.classes_
        category_probabilities = {
            cat: prob for cat, prob in zip(all_categories, probabilities)
        }

        # Sort probabilities
        sorted_probs = sorted(category_probabilities.items(), key=lambda x: x[1], reverse=True)

        result = {
            'text': transaction_text,
            'amount': amount,
            'predicted_category': category,
            'confidence': confidence,
            'all_probabilities': category_probabilities,
            'top_3_predictions': sorted_probs[:3]
        }

        return result

    def predict_batch(self, transactions):
        """
        Predict categories for multiple transactions

        Parameters:
        transactions (list): List of transaction texts or list of (text, amount) tuples

        Returns:
        pd.DataFrame: Predictions for all transactions
        """
        # Parse input
        if isinstance(transactions[0], tuple):
            texts = [t[0] for t in transactions]
            amounts = [t[1] for t in transactions]
        else:
            texts = transactions
            amounts = [None] * len(texts)

        # Create DataFrame
        df = pd.DataFrame({
            'text': texts,
            'amount': amounts
        })

        # Extract amounts where not provided
        for idx, amount in enumerate(amounts):
            if amount is None:
                df.at[idx, 'amount'] = self.preprocessor.extract_amount(texts[idx])

        # Preprocess
        df_processed = self.preprocessor.preprocess_dataset(df)

        # Extract features
        X = self.feature_engineer.transform_features(df_processed)

        # Make predictions
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)

        # Get category names
        categories = self.feature_engineer.label_encoder.inverse_transform(predictions)

        # Get confidence scores
        confidence_scores = np.max(probabilities, axis=1)

        # Create results DataFrame
        results_df = pd.DataFrame({
            'text': texts,
            'amount': df['amount'],
            'predicted_category': categories,
            'confidence': confidence_scores
        })

        return results_df

    def predict_with_explanation(self, transaction_text, amount=None, top_features=5):
        """
        Predict with explanation of why this prediction was made

        Parameters:
        transaction_text (str): Transaction text
        amount (float): Transaction amount (optional)
        top_features (int): Number of top contributing features to show

        Returns:
        dict: Prediction with explanation
        """
        # Get basic prediction
        result = self.predict_single(transaction_text, amount)

        # Get feature values for this transaction
        df = pd.DataFrame({
            'text': [transaction_text],
            'amount': [result['amount']]
        })
        df_processed = self.preprocessor.preprocess_dataset(df)
        X = self.feature_engineer.transform_features(df_processed)

        # Get predicted category index
        predicted_idx = list(self.feature_engineer.label_encoder.classes_).index(
            result['predicted_category']
        )

        # Get model coefficients for predicted category
        coefficients = self.model.coef_[predicted_idx]

        # Get feature names
        tfidf_vectorizer = joblib.load(os.path.join(self.model_dir, 'tfidf_vectorizer.pkl'))
        tfidf_features = tfidf_vectorizer.get_feature_names_out()
        numerical_features = ['amount', 'amount_log', 'amount_range', 'text_length', 'word_count', 'amount_per_word']
        feature_names = list(tfidf_features) + numerical_features

        # Calculate feature contributions (feature_value * coefficient)
        contributions = X[0] * coefficients

        # Get top contributing features
        top_indices = np.argsort(np.abs(contributions))[-top_features:][::-1]

        top_contributions = [
            {
                'feature': feature_names[idx],
                'value': X[0][idx],
                'coefficient': coefficients[idx],
                'contribution': contributions[idx]
            }
            for idx in top_indices
        ]

        result['explanation'] = {
            'top_contributing_features': top_contributions,
            'processed_text': df_processed['processed_text'].iloc[0],
            'keywords_found': df_processed['keywords'].iloc[0]
        }

        return result

    def interactive_predict(self):
        """
        Interactive prediction mode for testing
        """
        print("\n" + "="*60)
        print("INTERACTIVE EXPENSE PREDICTION")
        print("="*60)
        print("Enter transaction text to get prediction")
        print("Type 'quit' to exit")
        print("-"*60)

        while True:
            # Get input
            text = input("\nTransaction text: ").strip()

            if text.lower() == 'quit':
                print("Exiting...")
                break

            if not text:
                print("Please enter a valid transaction text")
                continue

            # Ask for amount (optional)
            amount_input = input("Amount (press Enter to auto-extract): ").strip()
            amount = float(amount_input) if amount_input else None

            # Make prediction
            result = self.predict_with_explanation(text, amount)

            # Display results
            print("\n" + "-"*60)
            print(f"Text: {result['text']}")
            print(f"Amount: Rs {result['amount']}")
            print(f"\nPredicted Category: {result['predicted_category']}")
            print(f"Confidence: {result['confidence']:.2%}")

            print("\nTop 3 Predictions:")
            for i, (cat, prob) in enumerate(result['top_3_predictions'], 1):
                print(f"{i}. {cat}: {prob:.2%}")

            print("\nExplanation:")
            print(f"Processed text: {result['explanation']['processed_text']}")
            print(f"Keywords: {', '.join(result['explanation']['keywords_found'])}")

            print("-"*60)


def main():
    """
    Demonstration of prediction functionality
    """
    print("Initializing predictor...")
    predictor = ExpensePredictor()

    # Test examples
    test_transactions = [
        "Swiggy Rs 450 paid",
        "Uber ride Rs 250",
        "Amazon shopping Rs 1500",
        "BookMyShow movie tickets Rs 600",
        "Electricity Bill Rs 2500",
        "Apollo Pharmacy Rs 350",
        "School Fees Rs 10000"
    ]

    print("\n" + "="*60)
    print("BATCH PREDICTION DEMO")
    print("="*60)

    # Batch prediction
    results = predictor.predict_batch(test_transactions)
    print("\nBatch Prediction Results:")
    print(results.to_string(index=False))

    # Detailed prediction with explanation
    print("\n" + "="*60)
    print("DETAILED PREDICTION WITH EXPLANATION")
    print("="*60)

    sample_text = "Zomato food delivery Rs 550"
    result = predictor.predict_with_explanation(sample_text)

    print(f"\nTransaction: {result['text']}")
    print(f"Amount: Rs {result['amount']}")
    print(f"\nPredicted Category: {result['predicted_category']}")
    print(f"Confidence: {result['confidence']:.2%}")

    print("\nAll Category Probabilities:")
    for cat, prob in sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True):
        print(f"  {cat}: {prob:.2%}")

    print("\nTop Contributing Features:")
    for feat in result['explanation']['top_contributing_features']:
        print(f"  {feat['feature']}: contribution = {feat['contribution']:.4f}")

    # Interactive mode (commented out for automated testing)
    # predictor.interactive_predict()


if __name__ == "__main__":
    main()
