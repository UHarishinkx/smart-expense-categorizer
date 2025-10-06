"""
Model Evaluation and Visualization Module
Creates visualizations and detailed analysis of model performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.metrics import precision_recall_fscore_support
import joblib
import os

class ModelEvaluator:
    """
    Comprehensive model evaluation with visualizations
    """

    def __init__(self, model_dir='../models'):
        """
        Initialize evaluator

        Parameters:
        model_dir (str): Directory containing saved model components
        """
        self.model_dir = model_dir
        self.model = None
        self.label_encoder = None

    def load_model_components(self):
        """
        Load saved model and label encoder
        """
        self.model = joblib.load(os.path.join(self.model_dir, 'logistic_model.pkl'))
        self.label_encoder = joblib.load(os.path.join(self.model_dir, 'label_encoder.pkl'))
        print("Model components loaded successfully")

    def plot_confusion_matrix(self, y_test, y_pred, save_path=None):
        """
        Create and display confusion matrix heatmap

        Parameters:
        y_test (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        save_path (str): Path to save plot (optional)
        """
        # Calculate confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        # Get category names
        categories = self.label_encoder.classes_

        # Create figure
        plt.figure(figsize=(10, 8))

        # Create heatmap
        sns.heatmap(
            cm,
            annot=True,  # Show numbers in cells
            fmt='d',  # Integer format
            cmap='Blues',  # Color scheme
            xticklabels=categories,
            yticklabels=categories,
            cbar_kws={'label': 'Count'}
        )

        plt.title('Confusion Matrix - Expense Categorization', fontsize=14, fontweight='bold')
        plt.ylabel('True Category', fontsize=12)
        plt.xlabel('Predicted Category', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")

        plt.show()

    def plot_classification_metrics(self, y_test, y_pred, save_path=None):
        """
        Plot precision, recall, and F1-score for each category

        Parameters:
        y_test (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        save_path (str): Path to save plot (optional)
        """
        # Get category names
        categories = self.label_encoder.classes_

        # Calculate metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_pred, labels=range(len(categories))
        )

        # Create DataFrame for plotting
        metrics_df = pd.DataFrame({
            'Category': categories,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
        })

        # Create figure with subplots
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Plot precision
        axes[0].bar(metrics_df['Category'], metrics_df['Precision'], color='skyblue')
        axes[0].set_title('Precision by Category', fontweight='bold')
        axes[0].set_ylabel('Precision')
        axes[0].set_ylim(0, 1.1)
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].axhline(y=metrics_df['Precision'].mean(), color='r', linestyle='--', label='Average')
        axes[0].legend()

        # Plot recall
        axes[1].bar(metrics_df['Category'], metrics_df['Recall'], color='lightgreen')
        axes[1].set_title('Recall by Category', fontweight='bold')
        axes[1].set_ylabel('Recall')
        axes[1].set_ylim(0, 1.1)
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].axhline(y=metrics_df['Recall'].mean(), color='r', linestyle='--', label='Average')
        axes[1].legend()

        # Plot F1-score
        axes[2].bar(metrics_df['Category'], metrics_df['F1-Score'], color='lightcoral')
        axes[2].set_title('F1-Score by Category', fontweight='bold')
        axes[2].set_ylabel('F1-Score')
        axes[2].set_ylim(0, 1.1)
        axes[2].tick_params(axis='x', rotation=45)
        axes[2].axhline(y=metrics_df['F1-Score'].mean(), color='r', linestyle='--', label='Average')
        axes[2].legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Classification metrics saved to {save_path}")

        plt.show()

        return metrics_df

    def plot_feature_importance(self, feature_names, top_n=15, save_path=None):
        """
        Plot top important features across all categories

        Parameters:
        feature_names (list): Names of all features
        top_n (int): Number of top features to display
        save_path (str): Path to save plot (optional)
        """
        # Get model coefficients
        coefficients = self.model.coef_

        # Calculate average absolute coefficient for each feature across all categories
        avg_importance = np.mean(np.abs(coefficients), axis=0)

        # Get top features
        top_indices = np.argsort(avg_importance)[-top_n:][::-1]

        # Create DataFrame
        importance_df = pd.DataFrame({
            'Feature': [feature_names[i] for i in top_indices],
            'Importance': avg_importance[top_indices]
        })

        # Create plot
        plt.figure(figsize=(10, 6))
        bars = plt.barh(range(len(importance_df)), importance_df['Importance'], color='steelblue')
        plt.yticks(range(len(importance_df)), importance_df['Feature'])
        plt.xlabel('Average Absolute Coefficient', fontsize=12)
        plt.title(f'Top {top_n} Important Features', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()  # Highest importance at top

        # Add value labels on bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2,
                    f'{width:.3f}',
                    ha='left', va='center', fontsize=9)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Feature importance plot saved to {save_path}")

        plt.show()

        return importance_df

    def analyze_misclassifications(self, X_test, y_test, y_pred, df_test, n_examples=5):
        """
        Analyze and display misclassified examples

        Parameters:
        X_test (np.ndarray): Test features
        y_test (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        df_test (pd.DataFrame): Original test data with text
        n_examples (int): Number of examples to show per category

        Returns:
        pd.DataFrame: Misclassified samples
        """
        # Find misclassified indices
        misclassified_mask = y_test != y_pred

        if not misclassified_mask.any():
            print("No misclassifications found!")
            return pd.DataFrame()

        # Get misclassified samples
        misclassified_df = df_test[misclassified_mask].copy()
        misclassified_df['true_category'] = self.label_encoder.inverse_transform(y_test[misclassified_mask])
        misclassified_df['predicted_category'] = self.label_encoder.inverse_transform(y_pred[misclassified_mask])

        # Get prediction probabilities for confidence analysis
        probabilities = self.model.predict_proba(X_test[misclassified_mask])
        misclassified_df['confidence'] = np.max(probabilities, axis=1)

        print("\n" + "="*80)
        print("MISCLASSIFICATION ANALYSIS")
        print("="*80)
        print(f"\nTotal misclassifications: {len(misclassified_df)}")
        print(f"Misclassification rate: {len(misclassified_df) / len(y_test) * 100:.2f}%")

        # Show examples
        print(f"\nSample misclassifications:")
        print("-"*80)
        for idx, row in misclassified_df.head(n_examples).iterrows():
            print(f"\nText: {row['text']}")
            print(f"True category: {row['true_category']}")
            print(f"Predicted category: {row['predicted_category']}")
            print(f"Confidence: {row['confidence']:.3f}")
            print(f"Amount: Rs {row['amount']}")
            print("-"*80)

        return misclassified_df

    def plot_confidence_distribution(self, X_test, y_test, save_path=None):
        """
        Plot distribution of prediction confidence scores

        Parameters:
        X_test (np.ndarray): Test features
        y_test (np.ndarray): True labels
        save_path (str): Path to save plot (optional)
        """
        # Get predictions and probabilities
        y_pred = self.model.predict(X_test)
        probabilities = self.model.predict_proba(X_test)
        confidence_scores = np.max(probabilities, axis=1)

        # Separate correct and incorrect predictions
        correct_mask = y_test == y_pred
        correct_confidence = confidence_scores[correct_mask]
        incorrect_confidence = confidence_scores[~correct_mask]

        # Create plot
        plt.figure(figsize=(10, 6))

        plt.hist(correct_confidence, bins=20, alpha=0.7, label='Correct Predictions',
                color='green', edgecolor='black')
        plt.hist(incorrect_confidence, bins=20, alpha=0.7, label='Incorrect Predictions',
                color='red', edgecolor='black')

        plt.xlabel('Confidence Score', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)

        # Add statistics
        stats_text = f'Correct predictions avg confidence: {correct_confidence.mean():.3f}\n'
        stats_text += f'Incorrect predictions avg confidence: {incorrect_confidence.mean():.3f}'
        plt.text(0.05, 0.95, stats_text, transform=plt.gca().transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confidence distribution plot saved to {save_path}")

        plt.show()

    def generate_comprehensive_report(self, X_test, y_test, df_test, output_dir='../static/screenshots'):
        """
        Generate complete evaluation report with all visualizations

        Parameters:
        X_test (np.ndarray): Test features
        y_test (np.ndarray): True labels
        df_test (pd.DataFrame): Original test data
        output_dir (str): Directory to save plots
        """
        os.makedirs(output_dir, exist_ok=True)

        print("\n" + "="*80)
        print("GENERATING COMPREHENSIVE EVALUATION REPORT")
        print("="*80)

        # Make predictions
        y_pred = self.model.predict(X_test)

        # Calculate overall accuracy
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nOverall Accuracy: {accuracy:.4f}")

        # Load feature names
        tfidf_vectorizer = joblib.load(os.path.join(self.model_dir, 'tfidf_vectorizer.pkl'))
        tfidf_features = tfidf_vectorizer.get_feature_names_out()
        numerical_features = ['amount', 'amount_log', 'amount_range', 'text_length', 'word_count', 'amount_per_word']
        feature_names = list(tfidf_features) + numerical_features

        # Generate all visualizations
        print("\nGenerating visualizations...")

        # 1. Confusion Matrix
        print("1. Confusion matrix...")
        self.plot_confusion_matrix(y_test, y_pred, save_path=os.path.join(output_dir, 'confusion_matrix.png'))

        # 2. Classification Metrics
        print("2. Classification metrics...")
        metrics_df = self.plot_classification_metrics(y_test, y_pred,
                                                      save_path=os.path.join(output_dir, 'classification_metrics.png'))

        # 3. Feature Importance
        print("3. Feature importance...")
        importance_df = self.plot_feature_importance(feature_names,
                                                     save_path=os.path.join(output_dir, 'feature_importance.png'))

        # 4. Confidence Distribution
        print("4. Confidence distribution...")
        self.plot_confidence_distribution(X_test, y_test,
                                         save_path=os.path.join(output_dir, 'confidence_distribution.png'))

        # 5. Misclassification Analysis
        print("5. Misclassification analysis...")
        misclassified_df = self.analyze_misclassifications(X_test, y_test, y_pred, df_test)

        print("\n" + "="*80)
        print("EVALUATION REPORT COMPLETED")
        print("="*80)
        print(f"All visualizations saved to {output_dir}/")

        return {
            'accuracy': accuracy,
            'metrics': metrics_df,
            'feature_importance': importance_df,
            'misclassified': misclassified_df
        }


def main():
    """
    Run complete evaluation pipeline
    """
    print("Starting evaluation pipeline...")

    # Import required modules
    from preprocessing import TextPreprocessor
    from feature_engineering import FeatureEngineer
    from sklearn.model_selection import train_test_split

    # Load data
    print("\n1. Loading data...")
    df = pd.read_csv('../data/transaction_dataset.csv')

    # Preprocess
    print("\n2. Preprocessing...")
    preprocessor = TextPreprocessor()
    df_processed = preprocessor.preprocess_dataset(df)

    # Load feature engineer and transform
    print("\n3. Loading feature engineering components...")
    feature_engineer = FeatureEngineer()
    feature_engineer.load_components()
    X = feature_engineer.transform_features(df_processed)
    y = feature_engineer.label_encoder.transform(df_processed['category'])

    # Split data (same split as training)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Get corresponding DataFrame for test set
    df_train, df_test = train_test_split(
        df_processed, test_size=0.2, random_state=42, stratify=df_processed['category']
    )

    # Initialize evaluator and load model
    print("\n4. Loading model...")
    evaluator = ModelEvaluator()
    evaluator.load_model_components()

    # Generate comprehensive report
    print("\n5. Generating evaluation report...")
    results = evaluator.generate_comprehensive_report(X_test, y_test, df_test)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
