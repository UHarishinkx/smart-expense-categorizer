"""
Model Training Module
Implements Logistic Regression classifier with hyperparameter tuning
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

class ExpenseClassifier:
    """
    Trains and manages the expense categorization model
    Uses Logistic Regression as the primary classifier
    """

    def __init__(self, random_state=42):
        """
        Initialize classifier

        Parameters:
        random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state

        # Logistic Regression Model
        # Logistic Regression is a linear model that predicts probability of each class
        # It works well for text classification and is interpretable
        self.model = None

        # Best hyperparameters found during tuning
        self.best_params = None

        # Store training history
        self.training_history = {}

    def train_model(self, X_train, y_train, perform_tuning=True):
        """
        Train the logistic regression model

        Parameters:
        X_train (np.ndarray): Training features
        y_train (np.ndarray): Training labels
        perform_tuning (bool): Whether to perform hyperparameter tuning

        Returns:
        LogisticRegression: Trained model
        """
        if perform_tuning:
            print("Performing hyperparameter tuning...")
            # Hyperparameter tuning using Grid Search
            # We test different values of C (regularization strength)
            # Lower C = stronger regularization (simpler model, less overfitting)
            # Higher C = weaker regularization (more complex model, may overfit)
            param_grid = {
                'C': [0.01, 0.1, 1.0, 10.0, 100.0],  # Regularization strength
                'penalty': ['l2'],  # L2 regularization (ridge)
                'solver': ['lbfgs'],  # Optimization algorithm
                'max_iter': [1000]  # Maximum iterations for convergence
            }

            # Create base model
            base_model = LogisticRegression(
                random_state=self.random_state,
                multi_class='multinomial'  # Multinomial for multi-class classification
            )

            # Perform grid search with cross-validation
            # Cross-validation splits data into folds and tests model on each fold
            # This gives more reliable estimate of model performance
            grid_search = GridSearchCV(
                base_model,
                param_grid,
                cv=5,  # 5-fold cross-validation
                scoring='accuracy',
                n_jobs=-1,  # Use all CPU cores
                verbose=1
            )

            # Fit grid search
            grid_search.fit(X_train, y_train)

            # Store best model and parameters
            self.model = grid_search.best_estimator_
            self.best_params = grid_search.best_params_

            print(f"\nBest parameters: {self.best_params}")
            print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

        else:
            # Train with default parameters
            print("Training with default parameters...")
            self.model = LogisticRegression(
                C=1.0,
                penalty='l2',
                solver='lbfgs',
                max_iter=1000,
                random_state=self.random_state,
                multi_class='multinomial'
            )
            self.model.fit(X_train, y_train)

        # Perform cross-validation to assess model stability
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5, scoring='accuracy')
        self.training_history['cv_scores'] = cv_scores
        self.training_history['cv_mean'] = cv_scores.mean()
        self.training_history['cv_std'] = cv_scores.std()

        print(f"\nCross-validation scores: {cv_scores}")
        print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

        return self.model

    def evaluate_model(self, X_test, y_test, label_encoder):
        """
        Evaluate model performance on test set

        Parameters:
        X_test (np.ndarray): Test features
        y_test (np.ndarray): Test labels
        label_encoder: Label encoder for converting numbers to category names

        Returns:
        dict: Evaluation metrics
        """
        # Make predictions
        y_pred = self.model.predict(X_test)

        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)

        # Get confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        # Get classification report (precision, recall, F1-score for each class)
        # Precision: Of all predicted positives, how many are actually positive
        # Recall: Of all actual positives, how many did we predict correctly
        # F1-score: Harmonic mean of precision and recall
        category_names = label_encoder.classes_
        report = classification_report(y_test, y_pred, target_names=category_names, output_dict=True)

        # Display results
        print("\n" + "="*60)
        print("MODEL EVALUATION RESULTS")
        print("="*60)
        print(f"\nAccuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=category_names))

        # Store evaluation results
        evaluation_results = {
            'accuracy': accuracy,
            'confusion_matrix': cm,
            'classification_report': report,
            'category_names': category_names
        }

        return evaluation_results

    def get_feature_importance(self, feature_names, label_encoder, top_n=10):
        """
        Get most important features for each category
        Logistic regression coefficients indicate feature importance

        Parameters:
        feature_names (list): Names of all features
        label_encoder: Label encoder for category names
        top_n (int): Number of top features to show per category

        Returns:
        dict: Feature importance for each category
        """
        # Get model coefficients
        # In logistic regression, larger absolute coefficient = more important feature
        coefficients = self.model.coef_

        # Get category names
        categories = label_encoder.classes_

        importance_dict = {}

        print("\n" + "="*60)
        print("TOP FEATURES FOR EACH CATEGORY")
        print("="*60)

        for idx, category in enumerate(categories):
            # Get coefficients for this category
            coef = coefficients[idx]

            # Get indices of top positive features (strong indicators of this category)
            top_positive_indices = np.argsort(coef)[-top_n:][::-1]

            # Get indices of top negative features (strong indicators NOT this category)
            top_negative_indices = np.argsort(coef)[:top_n]

            # Store importance
            importance_dict[category] = {
                'positive_features': [(feature_names[i], coef[i]) for i in top_positive_indices],
                'negative_features': [(feature_names[i], coef[i]) for i in top_negative_indices]
            }

            # Display
            print(f"\n{category}:")
            print(f"  Top positive features:")
            for feature, score in importance_dict[category]['positive_features'][:5]:
                print(f"    {feature}: {score:.4f}")

        return importance_dict

    def predict_with_confidence(self, X):
        """
        Make predictions with confidence scores

        Parameters:
        X (np.ndarray): Features to predict

        Returns:
        tuple: (predictions, confidence_scores)
        """
        # Get class predictions
        predictions = self.model.predict(X)

        # Get probability scores for all classes
        probabilities = self.model.predict_proba(X)

        # Confidence is the maximum probability for each prediction
        confidence_scores = np.max(probabilities, axis=1)

        return predictions, confidence_scores

    def save_model(self, output_dir='../models'):
        """
        Save trained model

        Parameters:
        output_dir (str): Directory to save model
        """
        os.makedirs(output_dir, exist_ok=True)

        model_path = os.path.join(output_dir, 'logistic_model.pkl')
        joblib.dump(self.model, model_path)

        # Save training history
        history_path = os.path.join(output_dir, 'training_history.pkl')
        joblib.dump(self.training_history, history_path)

        print(f"\nModel saved to {model_path}")

    def load_model(self, input_dir='../models'):
        """
        Load previously trained model

        Parameters:
        input_dir (str): Directory containing saved model
        """
        model_path = os.path.join(input_dir, 'logistic_model.pkl')
        self.model = joblib.load(model_path)

        # Load training history if available
        history_path = os.path.join(input_dir, 'training_history.pkl')
        if os.path.exists(history_path):
            self.training_history = joblib.load(history_path)

        print(f"Model loaded from {model_path}")


def main():
    """
    Complete training pipeline
    """
    print("Starting model training pipeline...")

    # Import required modules
    from preprocessing import TextPreprocessor
    from feature_engineering import FeatureEngineer

    # Load original dataset
    print("\n1. Loading dataset...")
    df = pd.read_csv('../data/transaction_dataset.csv')
    print(f"Dataset size: {len(df)} samples")

    # Preprocess data
    print("\n2. Preprocessing data...")
    preprocessor = TextPreprocessor()
    df_processed = preprocessor.preprocess_dataset(df)

    # Engineer features
    print("\n3. Engineering features...")
    feature_engineer = FeatureEngineer(max_features=100, ngram_range=(1, 2))
    X, y, feature_names = feature_engineer.fit_transform_features(df_processed)

    # Split data into train and test sets
    # 80% for training, 20% for testing
    print("\n4. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    # Train model
    print("\n5. Training model...")
    classifier = ExpenseClassifier(random_state=42)
    classifier.train_model(X_train, y_train, perform_tuning=True)

    # Evaluate model
    print("\n6. Evaluating model...")
    evaluation_results = classifier.evaluate_model(X_test, y_test, feature_engineer.label_encoder)

    # Get feature importance
    print("\n7. Analyzing feature importance...")
    feature_importance = classifier.get_feature_importance(
        feature_names,
        feature_engineer.label_encoder,
        top_n=10
    )

    # Save everything
    print("\n8. Saving components...")
    feature_engineer.save_components()
    classifier.save_model()

    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"Final test accuracy: {evaluation_results['accuracy']:.4f}")


if __name__ == "__main__":
    main()
