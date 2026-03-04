"""
Utility functions for model saving, loading, and visualization.
"""

import os
import pickle
from pathlib import Path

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
    def save_features(X: np.ndarray, y: np.ndarray, output_dir: str, feature_names: list = None) -> None:
        """
        Save feature and label arrays as numpy files.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Label array (n_samples,)
            output_dir: Directory to save files
            feature_names: Optional list of feature names

        Raises:
            RuntimeError: If save fails
        """
        try:
            os.makedirs(output_dir, exist_ok=True)
            X_path = os.path.join(output_dir, "X.npy")
            y_path = os.path.join(output_dir, "y.npy")

            np.save(X_path, X)
            np.save(y_path, y)

            print(f"Features saved to {X_path}")
            print(f"Labels saved to {y_path}")

            # Save feature names if provided
            if feature_names:
                feature_names_path = os.path.join(output_dir, "feature_names.txt")
                with open(feature_names_path, "w") as f:
                    f.write("Feature Index | Feature Name\n")
                    f.write("=" * 60 + "\n")
                    for idx, name in enumerate(feature_names):
                        f.write(f"{idx:3d} | {name}\n")
                print(f"Feature names saved to {feature_names_path}")

        except Exception as e:
            raise RuntimeError(f"Failed to save features: {str(e)}")


class Visualizer:
    """Visualization utilities."""

    @staticmethod
    def plot_feature_importance(
        feature_importance: np.ndarray,
        feature_names: list,
        output_path: str,
        top_n: int = 20
    ) -> None:
        """
        Plot and save feature importance.

        Args:
            feature_importance: Feature importance array
            feature_names: List of feature names
            output_path: Path to save plot
            top_n: Number of top features to display (default: 20)
        """
        try:
            # Get top N features
            top_indices = np.argsort(feature_importance)[-top_n:][::-1]
            top_importance = feature_importance[top_indices]
            top_names = [feature_names[i] for i in top_indices]

            # Create plot
            plt.figure(figsize=(12, 8))
            plt.barh(range(len(top_names)), top_importance)
            plt.yticks(range(len(top_names)), top_names)
            plt.xlabel("Feature Importance")
            plt.title(f"Top {top_n} Most Important Features")
            plt.tight_layout()

            # Save plot
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"Feature importance plot saved to {output_path}")
        except Exception as e:
            print(f"Warning: Failed to plot feature importance: {str(e)}")

    @staticmethod
    def plot_confusion_matrix(
        cm: np.ndarray,
        class_names: list,
        output_path: str
    ) -> None:
        """
        Plot and save confusion matrix.

        Args:
            cm: Confusion matrix array
            class_names: List of class names
            output_path: Path to save plot
        """
        try:
            plt.figure(figsize=(8, 6))
            
            # Plot confusion matrix
            im = plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            plt.title("Confusion Matrix")
            plt.colorbar(im)
            
            tick_marks = np.arange(len(class_names))
            plt.xticks(tick_marks, class_names, rotation=45)
            plt.yticks(tick_marks, class_names)
            
            # Add text annotations
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    plt.text(j, i, str(cm[i, j]),
                            ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
            
            plt.ylabel("True Label")
            plt.xlabel("Predicted Label")
            plt.tight_layout()
            
            # Save plot
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Confusion matrix plot saved to {output_path}")
        except Exception as e:
            print(f"Warning: Failed to plot confusion matrix: {str(e)}")

    @staticmethod
    def plot_training_history(history, output_path: str) -> None:
        """
        Plot and save training history (accuracy and loss curves).

        Args:
            history: Keras training history object
            output_path: Path to save plot
        """
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 4))

            # Accuracy plot
            axes[0].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
            axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
            axes[0].set_title('Model Accuracy', fontsize=12, fontweight='bold')
            axes[0].set_xlabel('Epoch', fontsize=11)
            axes[0].set_ylabel('Accuracy', fontsize=11)
            axes[0].legend(loc='lower right')
            axes[0].grid(alpha=0.3)

            # Loss plot
            axes[1].plot(history.history['loss'], label='Training Loss', linewidth=2)
            axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
            axes[1].set_title('Model Loss', fontsize=12, fontweight='bold')
            axes[1].set_xlabel('Epoch', fontsize=11)
            axes[1].set_ylabel('Loss', fontsize=11)
            axes[1].legend(loc='upper right')
            axes[1].grid(alpha=0.3)

            plt.tight_layout()

            # Save plot
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"Training history plot saved to {output_path}")
        except Exception as e:
            print(f"Warning: Failed to plot training history: {str(e)}")

    @staticmethod
    def plot_spectrogram_examples(
        spectrograms: np.ndarray,
        labels: np.ndarray,
        class_names: list,
        output_path: str,
        num_examples: int = 10
    ) -> None:
        """
        Plot and save example mel spectrograms.

        Args:
            spectrograms: Array of mel spectrograms
            labels: Class labels for each spectrogram
            class_names: List of class names
            output_path: Path to save plot
            num_examples: Number of examples to display (default: 10)
        """
        try:
            num_to_plot = min(num_examples, len(spectrograms))
            
            # Calculate grid size
            cols = 5
            rows = (num_to_plot + cols - 1) // cols

            fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3))
            
            if rows == 1:
                axes = axes.reshape(1, -1)
            elif cols == 1:
                axes = axes.reshape(-1, 1)

            for idx in range(num_to_plot):
                row = idx // cols
                col = idx % cols

                # Get spectrogram and label
                spec = spectrograms[idx][:, :, 0]  # Remove channel dimension
                label_idx = labels[idx]
                label_name = class_names[label_idx]

                # Plot
                im = axes[row, col].imshow(spec, aspect='auto', origin='lower', cmap='viridis')
                axes[row, col].set_title(f'Genre: {label_name}', fontweight='bold')
                axes[row, col].set_xlabel('Time Steps')
                axes[row, col].set_ylabel('Mel Bins')
                plt.colorbar(im, ax=axes[row, col], label='dB')

            # Hide unused subplots
            for idx in range(num_to_plot, rows * cols):
                row = idx // cols
                col = idx % cols
                axes[row, col].axis('off')

            plt.tight_layout()

            # Save plot
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"Spectrogram examples plot saved to {output_path}")
        except Exception as e:
            print(f"Warning: Failed to plot spectrogram examples: {str(e)}")


