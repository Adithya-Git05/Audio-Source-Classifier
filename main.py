"""
Main execution script for Audio Source Classification pipeline.
Supports folder-based multi-class audio classification.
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
    dataset_path = project_root / "dataset"

    print("=" * 80)
    print("AUDIO SOURCE CLASSIFICATION PIPELINE")
    print("=" * 80)
    print(f"Dataset path: {dataset_path}")
    print("=" * 80)

    try:
        # Step 1: Load Dataset
        print("\n[STEP 1] Loading Dataset from Folder Structure")
        print("-" * 80)
        
        data_loader = DataLoader(sample_rate=22050)
        audio_paths, labels, class_mapping, class_names = data_loader.load_dataset(
            str(dataset_path),
            balance=True
        )

        # Load audio files
        audio_batch, failed_indices = data_loader.load_audio_batch(audio_paths)

        # Remove failed samples using original indices
        if failed_indices:
            # Create boolean mask for valid samples (not failed)
            valid_mask = np.ones(len(audio_paths), dtype=bool)
            valid_mask[failed_indices] = False
            
            audio_paths = [p for i, p in enumerate(audio_paths) if valid_mask[i]]
            labels = labels[valid_mask]
            
            # audio_batch is already filtered (only contains successful loads)

        print(f"Successfully loaded {len(audio_batch)} audio files")

        # Step 2: Extract Features
        print("\n[STEP 2] Extracting Features")
        print("-" * 80)
        
        feature_extractor = FeatureExtractor(sample_rate=22050)
        X, feature_dim = feature_extractor.extract_batch(audio_batch)

        print(f"Feature matrix shape: {X.shape}")
        print(f"Features per sample: {feature_dim}")

        # Step 3: Save Features and Feature Names
        print("\n[STEP 3] Saving Features")
        print("-" * 80)
        
        feature_names = FeatureExtractor.get_feature_names()
        ModelSaver.save_features(X, labels, str(outputs_dir), feature_names)

        # Step 4: Split Data
        print("\n[STEP 4] Splitting Data (Stratified Train-Test Split)")
        print("-" * 80)
        
        model_trainer = ModelTrainer(n_estimators=100, random_state=42)
        X_train, X_test, y_train, y_test = model_trainer.split_data(
            X, labels, class_names, test_size=0.2
        )

        # Step 5: Train Model
        print("\n[STEP 5] Training Random Forest Classifier")
        print("-" * 80)
        
        model = model_trainer.train()

        # Step 6: Evaluate Model
        print("\n[STEP 6] Model Evaluation")
        print("-" * 80)
        
        eval_results = model_trainer.evaluate()

        # Step 7: Save Model
        print("\n[STEP 7] Saving Model and Artifacts")
        print("-" * 80)
        
        model_path = models_dir / "audio_classifier.pkl"
        ModelSaver.save_model(model, str(model_path))

        # Step 8: Visualize Results
        print("\n[STEP 8] Generating Visualizations")
        print("-" * 80)

        # Feature importance
        feature_importance = model_trainer.get_feature_importance()
        importance_path = outputs_dir / "feature_importance.png"
        Visualizer.plot_feature_importance(
            feature_importance,
            feature_names,
            str(importance_path),
            top_n=20
        )

        # Confusion matrix
        cm = eval_results["confusion_matrix"]
        confusion_matrix_path = outputs_dir / "confusion_matrix.png"
        Visualizer.plot_confusion_matrix(
            cm,
            class_names,
            str(confusion_matrix_path)
        )

        print("\n" + "=" * 80)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 80)
        print(f"Model saved to: {model_path}")
        print(f"Features saved to: {outputs_dir}/X.npy")
        print(f"Labels saved to: {outputs_dir}/y.npy")
        print(f"Visualizations saved to: {outputs_dir}/")
        print("=" * 80)

    except Exception as e:
        print(f"\nERROR: {str(e)}")
        raise


if __name__ == "__main__":
    main()
