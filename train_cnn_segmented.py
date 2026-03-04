"""
Training script for CNN-based music genre classification with audio segmentation.

Uses 3-second audio segments to increase training dataset size.
Each 30-second song produces ~10 segments, multiplying the training samples.

Architecture: Segmented Audio -> Mel Spectrograms -> 4-Layer CNN -> Genre Prediction
"""

import os
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import DataLoader
from cnn_model import SegmentedSpectrogramGenerator, CNNModel
from utils import ModelSaver, Visualizer


def main():
    """Execute CNN-based music genre classification pipeline with audio segmentation."""

    project_root = Path(__file__).parent
    models_dir = project_root / "models"
    outputs_dir = project_root / "outputs"
    dataset_path = project_root / "dataset"

    print("=" * 80)
    print("CNN GENRE CLASSIFICATION - SEGMENTED AUDIO TRAINING")
    print("=" * 80)
    print("Architecture: 3-Second Segments -> Mel Spectrogram -> 4-Layer CNN")
    print("=" * 80)

    try:
        # Step 1: Load audio file paths and labels
        print("\n[STEP 1] Loading Dataset from Folder Structure")
        print("-" * 80)

        data_loader = DataLoader(sample_rate=22050)
        audio_paths, labels, class_mapping, class_names = data_loader.load_dataset(
            str(dataset_path),
            balance=True
        )

        print(f"Found {len(class_names)} genres: {class_names}")
        print(f"Total audio files: {len(audio_paths)}")

        # Step 2: Generate segmented spectrograms
        print("\n[STEP 2] Segmenting Audio & Generating Mel Spectrograms")
        print("-" * 80)
        print(f"Segment duration: 3 seconds")
        print(f"Expected segments per file: ~10 (30-second tracks)")

        seg_gen = SegmentedSpectrogramGenerator(
            sample_rate=22050,
            n_mels=128,
            segment_duration=3.0
        )
        
        spectrograms, labels_segmented, failed_indices = seg_gen.batch_generate_segmented(
            audio_paths,
            labels
        )

        print(f"\nSpectrogram shape: {spectrograms.shape}")
        print(f"   Height (Mel bins): {spectrograms.shape[1]}")
        print(f"   Width (Time steps): {spectrograms.shape[2]}")
        print(f"   Channels: {spectrograms.shape[3]}")
        print(f"\nDataset expanded from {len(audio_paths)} songs to {len(spectrograms)} segments")

        # Step 3: Encode labels
        print("\n[STEP 3] Encoding Labels")
        print("-" * 80)

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(labels_segmented)
        y_categorical = to_categorical(y_encoded, num_classes=len(class_names))

        print(f"Encoded labels shape: {y_categorical.shape}")
        print(f"Classes: {class_names}")

        # Print class distribution
        print("\nSegment distribution by genre:")
        for i, class_name in enumerate(class_names):
            count = np.sum(y_encoded == i)
            print(f"  {class_name}: {count} segments")

        # Step 4: Stratified Train/Test Split
        print("\n[STEP 4] Splitting Data (Stratified 80/20)")
        print("-" * 80)

        X_train, X_test, y_train, y_test = train_test_split(
            spectrograms,
            y_categorical,
            test_size=0.2,
            random_state=42,
            stratify=y_encoded
        )

        print(f"Training set: {X_train.shape[0]} segments")
        print(f"Test set: {X_test.shape[0]} segments")

        # Validation split from training set
        X_train, X_val, y_train, y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.2,
            random_state=42,
            stratify=np.argmax(y_train, axis=1)
        )

        print(f"Validation set: {X_val.shape[0]} segments")

        # Step 5: Build CNN Model
        print("\n[STEP 5] Building Improved CNN Architecture")
        print("-" * 80)

        cnn_model = CNNModel(num_genres=len(class_names))
        input_shape = X_train.shape[1:]  # (height, width, channels)
        cnn_model.build_model(input_shape)

        print(f"Input shape: {input_shape}")
        print("\nModel architecture:")
        cnn_model.model.summary()

        # Step 6: Train Model
        print("\n[STEP 6] Training CNN Model")
        print("-" * 80)
        print(f"Epochs: 40, Batch size: 32, Optimizer: Adam")

        history = cnn_model.train(
            X_train, y_train,
            X_val, y_val,
            epochs=40,
            batch_size=32,
            verbose=1
        )

        # Step 7: Evaluate Model
        print("\n[STEP 7] Evaluating CNN Model on Test Set")
        print("-" * 80)

        results = cnn_model.evaluate(X_test, y_test)

        print(f"\nTest Accuracy: {results['accuracy']:.4f}")
        print(f"Test Loss: {results['loss']:.4f}")

        # Per-class metrics
        y_pred = results["predictions"]
        y_test_labels = results["true_labels"]

        print("\nClassification Report:")
        print(classification_report(
            y_test_labels,
            y_pred,
            target_names=class_names,
            zero_division=0
        ))

        # Confusion matrix
        cm = confusion_matrix(y_test_labels, y_pred)
        print("\nConfusion Matrix:")
        print(cm)

        # Step 8: Save Model and Artifacts
        print("\n[STEP 8] Saving Model and Artifacts")
        print("-" * 80)

        model_path = models_dir / "cnn_genre_classifier_segmented.h5"
        cnn_model.save(str(model_path))

        # Step 9: Visualizations
        print("\n[STEP 9] Generating Visualizations")
        print("-" * 80)

        visualizer = Visualizer()

        # Confusion matrix
        cm_path = outputs_dir / "cnn_confusion_matrix_segmented.png"
        visualizer.plot_confusion_matrix(cm, class_names, str(cm_path))
        print(f"Confusion matrix plot saved to {cm_path}")

        # Training history
        history_path = outputs_dir / "cnn_training_history_segmented.png"
        visualizer.plot_training_history(history, str(history_path))
        print(f"Training history plot saved to {history_path}")

        print("\n" + "=" * 80)
        print("SEGMENTED CNN PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 80)
        print(f"Model saved to: {models_dir}")
        print(f"Visualizations saved to: {outputs_dir}/")
        print("=" * 80)

    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
