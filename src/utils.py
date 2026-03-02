"""
Utility functions for model saving and visualization.
"""

import os
import pickle
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np


class ModelSaver:
    """Save and load models and data."""

    @staticmethod
    def save_model(model, model_path: str) -> None:
        """
        Save trained model using pickle.

        Args:
            model: Trained sklearn model
            model_path: Path to save model

        Raises:
            RuntimeError: If save fails
        """
        try:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
            print(f"Model saved to {model_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to save model: {str(e)}")

    @staticmethod
    def load_model(model_path: str):
        """
        Load trained model from pickle.

        Args:
            model_path: Path to saved model

        Returns:
            Loaded model

        Raises:
            RuntimeError: If load fails
        """
        try:
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            print(f"Model loaded from {model_path}")
            return model
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {str(e)}")

    @staticmethod
    def get_feature_names() -> list:
        """
        Generate descriptive feature names for all 54 audio features.

        Returns:
            List of 54 feature names

        Features (54 total):
            - MFCC: 13 coefficients × (mean + std) = 26 features
            - Chroma: 12 bins × (mean + std) = 24 features
            - Spectral Centroid: mean + std = 2 features
            - Zero Crossing Rate: mean + std = 2 features
        """
        feature_names = []

        # MFCC features (26: 13 means + 13 stds)
        for i in range(13):
            feature_names.append(f"mfcc_{i:02d}_mean")
        for i in range(13):
            feature_names.append(f"mfcc_{i:02d}_std")

        # Chroma features (24: 12 means + 12 stds)
        chroma_notes = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        for note in chroma_notes:
            feature_names.append(f"chroma_{note}_mean")
        for note in chroma_notes:
            feature_names.append(f"chroma_{note}_std")

        # Spectral Centroid features (2)
        feature_names.append("spectral_centroid_mean")
        feature_names.append("spectral_centroid_std")

        # Zero Crossing Rate features (2)
        feature_names.append("zcr_mean")
        feature_names.append("zcr_std")

        return feature_names

    @staticmethod
    def save_features(X: np.ndarray, y: np.ndarray, output_dir: str) -> None:
        """
        Save feature and label arrays as numpy files and create a feature names file.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Label array (n_samples,)
            output_dir: Directory to save files

        Raises:
            RuntimeError: If save fails
        """
        try:
            os.makedirs(output_dir, exist_ok=True)
            X_path = os.path.join(output_dir, "X.npy")
            y_path = os.path.join(output_dir, "y.npy")
            feature_names_path = os.path.join(output_dir, "feature_names.txt")

            np.save(X_path, X)
            np.save(y_path, y)

            # Save feature names
            feature_names = ModelSaver.get_feature_names()
            with open(feature_names_path, "w") as f:
                f.write("Feature Index | Feature Name\n")
                f.write("=" * 50 + "\n")
                for idx, name in enumerate(feature_names):
                    f.write(f"{idx:2d} | {name}\n")

            print(f"Features saved to {X_path}")
            print(f"Labels saved to {y_path}")
            print(f"Feature names saved to {feature_names_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to save features: {str(e)}")


class Visualizer:
    """Visualization utilities."""

    @staticmethod
    def plot_feature_importance(
        feature_importance: np.ndarray,
        output_path: str,
        top_n: int = 20
    ) -> None:
        """
        Plot and save feature importance with descriptive feature names.

        Args:
            feature_importance: Feature importance array
            output_path: Path to save plot
            top_n: Number of top features to display (default: 20)

        Raises:
            RuntimeError: If plot fails
        """
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Get feature names
            feature_names = ModelSaver.get_feature_names()

            # Get top features
            indices = np.argsort(feature_importance)[-top_n:][::-1]
            values = feature_importance[indices]
            names = [feature_names[i] for i in indices]

            # Create plot
            fig, ax = plt.subplots(figsize=(12, 8))
            y_pos = np.arange(len(indices))
            ax.barh(y_pos, values, color="steelblue")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(names, fontsize=10)
            ax.invert_yaxis()
            ax.set_xlabel("Importance", fontsize=12)
            ax.set_ylabel("Feature", fontsize=12)
            ax.set_title(f"Top {top_n} Feature Importance (Random Forest)", fontsize=14)
            ax.grid(axis="x", alpha=0.3)

            # Add value labels
            for i, v in enumerate(values):
                ax.text(v, i, f" {v:.4f}", va="center")

            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()

            print(f"Feature importance plot saved to {output_path}")

        except Exception as e:
            raise RuntimeError(f"Failed to plot feature importance: {str(e)}")

    @staticmethod
    def plot_confusion_matrix(
        confusion_matrix: np.ndarray,
        output_path: str
    ) -> None:
        """
        Plot and save confusion matrix.

        Args:
            confusion_matrix: Confusion matrix from sklearn
            output_path: Path to save plot

        Raises:
            RuntimeError: If plot fails
        """
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Create plot
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(confusion_matrix, cmap="Blues", aspect="auto")

            # Labels
            labels = ["free-sound", "sound-bible"]
            ax.set_xticks(range(2))
            ax.set_yticks(range(2))
            ax.set_xticklabels(labels)
            ax.set_yticklabels(labels)
            ax.set_xlabel("Predicted Label", fontsize=12)
            ax.set_ylabel("True Label", fontsize=12)
            ax.set_title("Confusion Matrix", fontsize=14)

            # Add values
            for i in range(2):
                for j in range(2):
                    text = ax.text(
                        j, i,
                        confusion_matrix[i, j],
                        ha="center", va="center",
                        color="white" if confusion_matrix[i, j] > confusion_matrix.max() / 2 else "black",
                        fontsize=14
                    )

            plt.colorbar(im, ax=ax)
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()

            print(f"Confusion matrix plot saved to {output_path}")

        except Exception as e:
            raise RuntimeError(f"Failed to plot confusion matrix: {str(e)}")
