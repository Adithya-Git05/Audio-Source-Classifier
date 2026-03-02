"""
Model training and evaluation module.
Trains RandomForestClassifier on CPU using scikit-learn with class imbalance fixes.
Uses SMOTE (Synthetic Minority Over-sampling Technique) to balance training data.
"""

from typing import Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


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

    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train and test sets using stratified split.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target labels (n_samples,)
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

        print(f"Train set size: {len(self.X_train)} samples")
        print(f"Test set size: {len(self.X_test)} samples")
        print(f"Train class distribution: {np.bincount(self.y_train)}")
        print(f"Test class distribution: {np.bincount(self.y_test)}")

        return self.X_train, self.X_test, self.y_train, self.y_test

    def train(self) -> RandomForestClassifier:
        """
        Train RandomForestClassifier with SMOTE and optimized class weights.
        
        Fixes class imbalance by:
        1. Applying SMOTE at 50% ratio (creates synthetic samples to reach 50% of majority class)
        2. Using moderate class weights to penalize minority class misclassification

        Returns:
            Trained model

        Raises:
            RuntimeError: If training data is not set
        """
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("Training data not set. Call split_data first.")

        # Step 1: Apply SMOTE at 50% sampling ratio (not full balance)
        print("\nApplying SMOTE (Synthetic Minority Over-sampling at 50% ratio)...")
        smote = SMOTE(sampling_strategy=0.5, random_state=self.random_state, k_neighbors=3)
        X_train_balanced, y_train_balanced = smote.fit_resample(self.X_train, self.y_train)
        
        original_distribution = np.bincount(self.y_train)
        balanced_distribution = np.bincount(y_train_balanced)
        print(f"Original training distribution: {original_distribution}")
        print(f"Balanced training distribution: {balanced_distribution}")
        print(f"New synthetic samples created: {len(X_train_balanced) - len(self.X_train)}")

        # Step 2: Train with moderate class weights
        print("\nTraining RandomForestClassifier (scikit-learn)...")
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            class_weight={0: 1, 1: 5},  # Give sound-bible 5x weight (moderate penalty)
            random_state=self.random_state,
            n_jobs=-1,
            verbose=0,
            max_depth=15
        )

        self.model.fit(X_train_balanced, y_train_balanced)
        print("Training completed.")

        return self.model

    def evaluate(self) -> dict:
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

        print("\nEvaluating model on test set...")

        # Predictions
        y_pred = self.model.predict(self.X_test)

        # Accuracy
        accuracy = self.model.score(self.X_test, self.y_test)
        print(f"Test Accuracy: {accuracy:.4f}")

        # Classification report
        print("\nClassification Report:")
        report = classification_report(
            self.y_test,
            y_pred,
            target_names=["free-sound", "sound-bible"],
            digits=4
        )
        print(report)

        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print(f"Confusion Matrix:\n{cm}")

        return {
            "accuracy": accuracy,
            "y_pred": y_pred,
            "classification_report": report,
            "confusion_matrix": cm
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
