"""
Feature Engineering Module
Implements TF-IDF vectorization and additional numerical features
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

class FeatureEngineer:
    """
    Creates features from preprocessed transaction data
    Combines TF-IDF text features with numerical features
    """

    def __init__(self, max_features=100, ngram_range=(1, 2)):
        """
        Initialize feature engineering components

        Parameters:
        max_features (int): Maximum number of TF-IDF features
        ngram_range (tuple): Range of n-grams for TF-IDF
        """
        # TF-IDF vectorizer for text features
        # TF-IDF (Term Frequency-Inverse Document Frequency) converts text to numerical vectors
        # It considers both word frequency and importance across documents
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,  # Consider single words and bigrams
            min_df=2,  # Ignore terms that appear in less than 2 documents
            max_df=0.8,  # Ignore terms that appear in more than 80% of documents
            sublinear_tf=True  # Apply sublinear scaling to term frequency
        )

        # Label encoder for converting category names to numbers
        self.label_encoder = LabelEncoder()

        # Scaler for normalizing numerical features
        self.scaler = StandardScaler()

        # Store feature names for interpretability
        self.feature_names = []

    def create_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional features from transaction amount

        Parameters:
        df (pd.DataFrame): Dataset with amount column

        Returns:
        pd.DataFrame: Dataset with additional amount-based features
        """
        df_features = df.copy()

        # Log transformation of amount (helps with skewed distribution)
        df_features['amount_log'] = np.log1p(df['amount'].astype(float))

        # Amount range categories (low, medium, high, very high)
        # These thresholds are based on typical Indian transaction patterns
        amount = df['amount']
        df_features['amount_range'] = pd.cut(
            amount,
            bins=[0, 200, 1000, 5000, float('inf')],
            labels=['low', 'medium', 'high', 'very_high']
        )

        # Convert categorical amount range to numerical
        amount_range_mapping = {'low': 1, 'medium': 2, 'high': 3, 'very_high': 4}
        df_features['amount_range_num'] = df_features['amount_range'].map(amount_range_mapping)

        # Amount per word (indicates verbosity of transaction message)
        df_features['amount_per_word'] = df['amount'] / (df['word_count'] + 1)

        return df_features

    def fit_transform_features(self, df: pd.DataFrame, text_column: str = 'processed_text',
                               target_column: str = 'category') -> tuple:
        """
        Fit feature extractors and transform training data

        Parameters:
        df (pd.DataFrame): Training dataset
        text_column (str): Column containing preprocessed text
        target_column (str): Column containing category labels

        Returns:
        tuple: (X_features, y_encoded, feature_names)
        """
        # Create amount-based features
        df_with_features = self.create_amount_features(df)

        # Fit and transform TF-IDF on text
        # This learns which words are important and converts text to vectors
        tfidf_features = self.tfidf_vectorizer.fit_transform(df[text_column])
        tfidf_feature_names = self.tfidf_vectorizer.get_feature_names_out()

        # Prepare numerical features
        numerical_features = df_with_features[[
            'amount',
            'amount_log',
            'amount_range_num',
            'text_length',
            'word_count',
            'amount_per_word'
        ]].values

        # Fit and transform scaler on numerical features
        # Scaling ensures all features are on similar scale (important for logistic regression)
        numerical_features_scaled = self.scaler.fit_transform(numerical_features)

        # Combine TF-IDF features with numerical features
        # Convert sparse TF-IDF matrix to dense array for concatenation
        tfidf_dense = tfidf_features.toarray()
        X_combined = np.hstack([tfidf_dense, numerical_features_scaled])

        # Create feature names for interpretability
        numerical_feature_names = [
            'amount', 'amount_log', 'amount_range',
            'text_length', 'word_count', 'amount_per_word'
        ]
        self.feature_names = list(tfidf_feature_names) + numerical_feature_names

        # Encode target labels (convert category names to numbers)
        y_encoded = self.label_encoder.fit_transform(df[target_column])

        return X_combined, y_encoded, self.feature_names

    def transform_features(self, df: pd.DataFrame, text_column: str = 'processed_text') -> np.ndarray:
        """
        Transform new data using fitted feature extractors

        Parameters:
        df (pd.DataFrame): New dataset to transform
        text_column (str): Column containing preprocessed text

        Returns:
        np.ndarray: Feature matrix
        """
        # Create amount-based features
        df_with_features = self.create_amount_features(df)

        # Transform text using fitted TF-IDF vectorizer
        tfidf_features = self.tfidf_vectorizer.transform(df[text_column])

        # Prepare numerical features
        numerical_features = df_with_features[[
            'amount',
            'amount_log',
            'amount_range_num',
            'text_length',
            'word_count',
            'amount_per_word'
        ]].values

        # Transform numerical features using fitted scaler
        numerical_features_scaled = self.scaler.transform(numerical_features)

        # Combine features
        tfidf_dense = tfidf_features.toarray()
        X_combined = np.hstack([tfidf_dense, numerical_features_scaled])

        return X_combined

    def save_components(self, output_dir: str = '../models'):
        """
        Save fitted feature engineering components for later use

        Parameters:
        output_dir (str): Directory to save components
        """
        os.makedirs(output_dir, exist_ok=True)

        # Save TF-IDF vectorizer
        joblib.dump(self.tfidf_vectorizer, os.path.join(output_dir, 'tfidf_vectorizer.pkl'))

        # Save label encoder
        joblib.dump(self.label_encoder, os.path.join(output_dir, 'label_encoder.pkl'))

        # Save scaler
        joblib.dump(self.scaler, os.path.join(output_dir, 'scaler.pkl'))

        print(f"Feature engineering components saved to {output_dir}/")

    def load_components(self, input_dir: str = '../models'):
        """
        Load previously saved feature engineering components

        Parameters:
        input_dir (str): Directory containing saved components
        """
        # Load TF-IDF vectorizer
        self.tfidf_vectorizer = joblib.load(os.path.join(input_dir, 'tfidf_vectorizer.pkl'))

        # Load label encoder
        self.label_encoder = joblib.load(os.path.join(input_dir, 'label_encoder.pkl'))

        # Load scaler
        self.scaler = joblib.load(os.path.join(input_dir, 'scaler.pkl'))

        # Reconstruct feature names
        tfidf_feature_names = self.tfidf_vectorizer.get_feature_names_out()
        numerical_feature_names = [
            'amount', 'amount_log', 'amount_range',
            'text_length', 'word_count', 'amount_per_word'
        ]
        self.feature_names = list(tfidf_feature_names) + numerical_feature_names

        print(f"Feature engineering components loaded from {input_dir}/")

    def get_feature_importance_from_tfidf(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get most important TF-IDF features (words with highest average TF-IDF scores)

        Parameters:
        top_n (int): Number of top features to return

        Returns:
        pd.DataFrame: Top features with their importance scores
        """
        # Get feature names
        feature_names = self.tfidf_vectorizer.get_feature_names_out()

        # This is a simplified importance measure
        # In actual model training, we'll use logistic regression coefficients
        return pd.DataFrame({
            'feature': feature_names[:top_n],
            'type': 'tfidf'
        })


def main():
    """
    Test feature engineering on preprocessed dataset
    """
    print("Loading preprocessed dataset...")
    df = pd.read_csv('../data/processed_data.csv')

    print(f"\nDataset shape: {df.shape}")
    print(f"Categories: {df['category'].unique()}")

    # Initialize feature engineer
    feature_engineer = FeatureEngineer(max_features=100, ngram_range=(1, 2))

    # Fit and transform features
    print("\nExtracting features...")
    X, y, feature_names = feature_engineer.fit_transform_features(df)

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Number of features: {len(feature_names)}")
    print(f"Target shape: {y.shape}")

    # Display category encoding
    print("\nCategory encoding:")
    categories = feature_engineer.label_encoder.classes_
    for idx, category in enumerate(categories):
        print(f"{idx}: {category}")

    # Save feature engineering components
    feature_engineer.save_components()

    # Display sample features
    print("\nSample feature names (first 10):")
    for i, name in enumerate(feature_names[:10]):
        print(f"{i+1}. {name}")

    print("\nSample feature names (last 10 - numerical features):")
    for i, name in enumerate(feature_names[-10:]):
        print(f"{len(feature_names)-9+i}. {name}")

    # Display feature statistics
    print("\nFeature statistics:")
    print(f"Mean feature value: {X.mean():.4f}")
    print(f"Std feature value: {X.std():.4f}")
    print(f"Min feature value: {X.min():.4f}")
    print(f"Max feature value: {X.max():.4f}")


if __name__ == "__main__":
    main()
