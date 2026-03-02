"""
Main execution script for Audio Source Classification pipeline.
"""

import os
import sys
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import DataLoader
from feature_extraction import FeatureExtractor
from train import ModelTrainer
from utils import ModelSaver, Visualizer


def main():
    """Execute the complete audio classification pipeline."""

    # Define paths
    project_root = Path(__file__).parent
    models_dir = project_root / "models"
    outputs_dir = project_root / "outputs"

    print("=" * 70)
    print("AUDIO SOURCE CLASSIFICATION PIPELINE")
    print("=" * 70)
    print("Training Backend: CPU (scikit-learn)")
    print("=" * 70)

    try:
        # Step 1: Load Dataset
        print("\n[STEP 1] Loading Dataset")
        print("-" * 70)
        data_loader = DataLoader(max_duration=2.0, sample_rate=16000)
        audio_paths, labels, label_indices = data_loader.load_dataset()

        # Remove any samples that failed loading
        audio_batch, failed_indices = data_loader.load_audio_batch(audio_paths)

        if failed_indices:
            audio_batch = np.delete(audio_batch, failed_indices, axis=0)
            audio_paths = [p for i, p in enumerate(audio_paths) if i not in failed_indices]
            labels = [l for i, l in enumerate(labels) if i not in failed_indices]
            label_indices = [idx for i, idx in enumerate(label_indices) if i not in failed_indices]

        label_indices = np.array(label_indices)

        print(f"Successfully loaded {len(audio_batch)} audio files")
        print(f"Audio shape: {audio_batch.shape}")

        # Step 2: Extract Features
        print("\n[STEP 2] Extracting Features")
        print("-" * 70)
        feature_extractor = FeatureExtractor(sample_rate=16000, n_mfcc=13)
        X, feature_dim = feature_extractor.extract_batch(audio_batch)

        print(f"Feature matrix shape: {X.shape}")
        print(f"Features per sample: {feature_dim}")

        # Step 3: Save Features
        print("\n[STEP 3] Saving Features")
        print("-" * 70)
        ModelSaver.save_features(X, label_indices, str(outputs_dir))

        # Step 4: Split Data
        print("\n[STEP 4] Splitting Data (Stratified Train-Test Split)")
        print("-" * 70)
        model_trainer = ModelTrainer(n_estimators=100, random_state=42)
        X_train, X_test, y_train, y_test = model_trainer.split_data(
            X, label_indices, test_size=0.2
        )

        # Step 5: Train Model
        print("\n[STEP 5] Training Random Forest Classifier")
        print("-" * 70)
        model = model_trainer.train()

        # Step 6: Evaluate Model
        print("\n[STEP 6] Model Evaluation")
        print("-" * 70)
        eval_results = model_trainer.evaluate()

        # Step 7: Save Model
        print("\n[STEP 7] Saving Model and Artifacts")
        print("-" * 70)
        model_path = models_dir / "audio_classifier.pkl"
        ModelSaver.save_model(model, str(model_path))

        # Step 8: Visualize Results
        print("\n[STEP 8] Generating Visualizations")
        print("-" * 70)

        # Feature importance
        feature_importance = model_trainer.get_feature_importance()
        importance_path = outputs_dir / "feature_importance.png"
        Visualizer.plot_feature_importance(feature_importance, str(importance_path), top_n=20)

        # Confusion matrix
        confusion_matrix_path = outputs_dir / "confusion_matrix.png"
        Visualizer.plot_confusion_matrix(
            eval_results["confusion_matrix"],
            str(confusion_matrix_path)
        )

        # Step 9: Summary
        print("\n" + "=" * 70)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 70)
        print(f"\nOutputs saved to: {outputs_dir.absolute()}")
        print(f"Model saved to: {model_path.absolute()}")
        print(f"\nGenerated files:")
        print(f"  - audio_classifier.pkl (trained model)")
        print(f"  - X.npy (feature matrix)")
        print(f"  - y.npy (labels)")
        print(f"  - feature_importance.png")
        print(f"  - confusion_matrix.png")
        print("\n" + "=" * 70)

    except Exception as e:
        print(f"\n{'=' * 70}")
        print(f"ERROR: {str(e)}")
        print(f"{'=' * 70}")
        sys.exit(1)


if __name__ == "__main__":
    main()
