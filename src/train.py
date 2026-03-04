"""
Model training and evaluation module.
Trains RandomForestClassifier on balanced datasets.
"""

from typing import Tuple, Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split


class ModelTrainer:
    """Train and evaluate RandomForestClassifier."""

    def __init__(self, n_estimators: int = 100, random_state: int = 42):
        """
        Initialize ModelTrainer.

        Args:
            n_estimators: Number of trees in random forest (default: 100)
            random_state: Random seed for reproducibility (default: 42)
        """
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.class_names = None

    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        class_names: list,
        test_size: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train and test sets using stratified split.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target labels (n_samples,)
            class_names: List of class names
            test_size: Proportion of data for testing (default: 0.2)

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)

        Raises:
            ValueError: If shapes are invalid or too few samples
        """
        if X.shape[0] != len(y):
            raise ValueError("X and y have different number of samples")

        if X.shape[0] < 4:
            raise ValueError("Not enough samples for stratified split")

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y
        )
        
        self.class_names = class_names

        print(f"Train set size: {len(self.X_train)} samples")
        print(f"Test set size: {len(self.X_test)} samples")
        print(f"Train class distribution:")
        for idx, class_name in enumerate(class_names):
            count = np.sum(self.y_train == idx)
            print(f"  {class_name}: {count}")
        print(f"Test class distribution:")
        for idx, class_name in enumerate(class_names):
            count = np.sum(self.y_test == idx)
            print(f"  {class_name}: {count}")

        return self.X_train, self.X_test, self.y_train, self.y_test

    def train(self) -> RandomForestClassifier:
        """
        Train RandomForestClassifier.

        Returns:
            Trained model

        Raises:
            RuntimeError: If training data is not set
        """
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("Training data not set. Call split_data first.")

        print("\nTraining RandomForestClassifier...")
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=0,
            max_depth=20
        )

        self.model.fit(self.X_train, self.y_train)
        print("Training completed.")

        # Training accuracy
        train_accuracy = self.model.score(self.X_train, self.y_train)
        print(f"Training Accuracy: {train_accuracy:.4f}")

        return self.model

    def evaluate(self) -> Dict:
        """
        Evaluate model on test set.

        Returns:
            Dictionary with evaluation metrics

        Raises:
            RuntimeError: If model is not trained
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train first.")

        if self.X_test is None or self.y_test is None:
            raise RuntimeError("Test data not set. Call split_data first.")

        print("\n" + "=" * 70)
        print("MODEL EVALUATION ON TEST SET")
        print("=" * 70)

        # Predictions
        y_pred = self.model.predict(self.X_test)

        # Accuracy
        accuracy = accuracy_score(self.y_test, y_pred)
        print(f"\nOverall Accuracy: {accuracy:.4f}")

        # Classification report
        print("\nClassification Report:")
        print(classification_report(
            self.y_test,
            y_pred,
            target_names=self.class_names,
            digits=4
        ))

        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print("Confusion Matrix:")
        print(cm)

        return {
            "accuracy": accuracy,
            "confusion_matrix": cm,
            "predictions": y_pred
        }

    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importance from trained model.

        Returns:
            Feature importance array

        Raises:
            RuntimeError: If model is not trained
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train first.")

        return self.model.feature_importances_

    def get_model(self) -> RandomForestClassifier:
        """
        Get trained model.

        Returns:
            Trained RandomForestClassifier

        Raises:
            RuntimeError: If model is not trained
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train first.")

        return self.model
