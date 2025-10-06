"""
Data Preprocessing Module
Handles text cleaning and preparation for feature extraction
"""

import pandas as pd
import re
import string
from typing import List, Tuple

class TextPreprocessor:
    """
    Preprocesses transaction text for machine learning
    Performs cleaning, normalization, and feature extraction
    """

    def __init__(self):
        # Common words to remove (stop words specific to transaction SMS)
        self.stop_words = {
            'rs', 'paid', 'payment', 'transaction', 'debited', 'debit',
            'successful', 'spent', 'charged', 'via', 'upi', 'completed',
            'to', 'at', 'of', 'the', 'a', 'an', 'and', 'or', 'you'
        }

        # Merchant name mappings to handle variations
        self.merchant_mappings = {
            'swiggy': 'swiggy',
            'zomato': 'zomato',
            'uber': 'uber',
            'ola': 'ola',
            'amazon': 'amazon',
            'flipkart': 'flipkart',
            'myntra': 'myntra',
            'irctc': 'irctc',
            'bookmyshow': 'bookmyshow',
            'netflix': 'netflix',
            'apollo': 'apollo',
            'pharmacy': 'pharmacy',
            'dominos': 'dominos',
            'mcdonalds': 'mcdonalds',
            'kfc': 'kfc',
            'rapido': 'rapido',
            'paytm': 'paytm',
            'phonepe': 'phonepe',
            'gpay': 'gpay'
        }

    def clean_text(self, text: str) -> str:
        """
        Basic text cleaning operations

        Parameters:
        text (str): Raw transaction text

        Returns:
        str: Cleaned text
        """
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()

        # Remove special characters but keep spaces
        # Keep alphanumeric and spaces only
        text = re.sub(r'[^a-z0-9\s]', ' ', text)

        # Remove extra spaces again after removing special chars
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def extract_amount(self, text: str) -> float:
        """
        Extract numerical amount from transaction text

        Parameters:
        text (str): Transaction text

        Returns:
        float: Extracted amount (0 if not found)
        """
        # Pattern to match amounts (handles various formats)
        # Matches: 250, 1500, 12345
        amount_pattern = r'\b(\d+)\b'
        matches = re.findall(amount_pattern, text)

        if matches:
            # Return the largest number found (likely the amount)
            # Filter out single digits which are unlikely to be amounts
            amounts = [int(m) for m in matches if int(m) >= 10]
            return max(amounts) if amounts else 0

        return 0

    def extract_merchant_keywords(self, text: str) -> List[str]:
        """
        Extract important keywords, especially merchant names

        Parameters:
        text (str): Cleaned transaction text

        Returns:
        List[str]: List of important keywords
        """
        # Split into words
        words = text.split()

        # Remove stop words and numbers
        keywords = [
            word for word in words
            if word not in self.stop_words and not word.isdigit()
        ]

        # Normalize known merchant names
        normalized_keywords = []
        for word in keywords:
            # Check if word matches any known merchant mapping
            matched = False
            for key, value in self.merchant_mappings.items():
                if key in word:
                    normalized_keywords.append(value)
                    matched = True
                    break
            if not matched:
                normalized_keywords.append(word)

        return normalized_keywords

    def remove_amount_from_text(self, text: str) -> str:
        """
        Remove numeric amounts from text to focus on merchant/category keywords

        Parameters:
        text (str): Transaction text

        Returns:
        str: Text with amounts removed
        """
        # Remove all numbers
        text = re.sub(r'\b\d+\b', '', text)
        # Clean up extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def preprocess_transaction(self, text: str, extract_amount_flag: bool = True) -> Tuple[str, float]:
        """
        Complete preprocessing pipeline for a single transaction

        Parameters:
        text (str): Raw transaction text
        extract_amount_flag (bool): Whether to extract amount separately

        Returns:
        Tuple[str, float]: (processed_text, amount)
        """
        # Extract amount before cleaning (easier to extract from raw text)
        amount = 0
        if extract_amount_flag:
            amount = self.extract_amount(text)

        # Clean the text
        cleaned = self.clean_text(text)

        # Remove amount from text (so model focuses on keywords)
        processed = self.remove_amount_from_text(cleaned)

        return processed, amount

    def preprocess_dataset(self, df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
        """
        Preprocess entire dataset

        Parameters:
        df (pd.DataFrame): Raw dataset
        text_column (str): Name of text column

        Returns:
        pd.DataFrame: Preprocessed dataset with additional columns
        """
        df_processed = df.copy()

        # Apply preprocessing to each transaction
        preprocessing_results = df_processed[text_column].apply(
            lambda x: self.preprocess_transaction(x)
        )

        # Split results into separate columns
        df_processed['processed_text'] = preprocessing_results.apply(lambda x: x[0])
        df_processed['extracted_amount'] = preprocessing_results.apply(lambda x: x[1])

        # If amount column doesn't exist, use extracted amount
        if 'amount' not in df_processed.columns:
            df_processed['amount'] = df_processed['extracted_amount']

        # Extract keywords for analysis
        df_processed['keywords'] = df_processed['processed_text'].apply(
            self.extract_merchant_keywords
        )

        # Calculate text length features
        df_processed['text_length'] = df_processed['processed_text'].apply(len)
        df_processed['word_count'] = df_processed['processed_text'].apply(
            lambda x: len(x.split())
        )

        return df_processed


def main():
    """
    Test preprocessing on the generated dataset
    """
    print("Loading dataset...")
    df = pd.read_csv('../data/transaction_dataset.csv')

    print("\nOriginal data sample:")
    print(df.head())

    # Initialize preprocessor
    preprocessor = TextPreprocessor()

    # Preprocess dataset
    print("\nPreprocessing dataset...")
    df_processed = preprocessor.preprocess_dataset(df)

    print("\nProcessed data sample:")
    print(df_processed[['text', 'processed_text', 'amount', 'category']].head(10))

    # Save processed dataset
    output_path = '../data/processed_data.csv'
    df_processed.to_csv(output_path, index=False)
    print(f"\nProcessed dataset saved to {output_path}")

    # Display preprocessing statistics
    print("\nPreprocessing Statistics:")
    print(f"Average text length: {df_processed['text_length'].mean():.2f}")
    print(f"Average word count: {df_processed['word_count'].mean():.2f}")
    print(f"Amount extraction success rate: {(df_processed['extracted_amount'] > 0).mean() * 100:.2f}%")


if __name__ == "__main__":
    main()
