"""
CNN-based model for music genre classification using Mel spectrograms.
Implements a convolutional neural network for spectrogram-based audio classification.
"""

from typing import Tuple
import numpy as np
from pathlib import Path

import librosa
from tqdm import tqdm

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError:
    print("TensorFlow not installed. Install with: pip install tensorflow")
    raise


class SpectrogramGenerator:
    """Generate Mel spectrograms from audio files."""

    def __init__(self, sample_rate: int = 22050, n_mels: int = 128, duration: float = 30.0):
        """
        Initialize SpectrogramGenerator.

        Args:
            sample_rate: Sample rate for audio (default: 22050)
            n_mels: Number of Mel bins (default: 128)
            duration: Maximum audio duration in seconds (default: 30)
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.duration = duration
        self.max_samples = int(sample_rate * duration)

    def load_audio(self, audio_path: str) -> np.ndarray:
        """
        Load audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Audio time series

        Raises:
            RuntimeError: If audio cannot be loaded
        """
        try:
            audio, _ = librosa.load(
                audio_path,
                sr=self.sample_rate,
                mono=True,
                duration=self.duration
            )
            return audio
        except Exception as e:
            raise RuntimeError(f"Failed to load audio {audio_path}: {str(e)}")

    def generate_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Generate Mel spectrogram from audio.

        Args:
            audio: Audio time series

        Returns:
            Mel spectrogram in dB scale (n_mels, time_steps)

        Raises:
            ValueError: If audio is invalid
        """
        if audio is None or len(audio) == 0:
            raise ValueError("Audio array is empty")

        try:
            # Compute Mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sample_rate,
                n_mels=self.n_mels
            )

            # Convert to dB scale
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

            return mel_spec_db

        except Exception as e:
            raise ValueError(f"Spectrogram generation failed: {str(e)}")

    def normalize_spectrogram(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        Normalize spectrogram to 0-1 range.

        Args:
            mel_spec: Mel spectrogram

        Returns:
            Normalized spectrogram
        """
        min_val = np.min(mel_spec)
        max_val = np.max(mel_spec)

        if max_val - min_val == 0:
            return mel_spec

        normalized = (mel_spec - min_val) / (max_val - min_val)
        return normalized

    def pad_or_truncate(self, mel_spec: np.ndarray, target_time_steps: int = 130) -> np.ndarray:
        """
        Pad or truncate spectrogram to fixed time steps.

        Args:
            mel_spec: Mel spectrogram (n_mels, time_steps)
            target_time_steps: Target number of time steps (default: 130)

        Returns:
            Padded/truncated spectrogram (n_mels, target_time_steps)
        """
        current_time_steps = mel_spec.shape[1]

        if current_time_steps < target_time_steps:
            # Pad with zeros
            padding = target_time_steps - current_time_steps
            mel_spec = np.pad(mel_spec, ((0, 0), (0, padding)), mode='constant')
        elif current_time_steps > target_time_steps:
            # Truncate
            mel_spec = mel_spec[:, :target_time_steps]

        return mel_spec

    def batch_generate(self, audio_paths: list) -> Tuple[np.ndarray, list]:
        """
        Generate spectrograms from multiple audio files.

        Args:
            audio_paths: List of audio file paths

        Returns:
            Tuple of (spectrograms, failed_indices)
                - spectrograms: Array of shape (n_samples, n_mels, time_steps, 1)
                - failed_indices: Indices of failed files
        """
        spectrograms = []
        failed_indices = []

        for idx, path in enumerate(tqdm(audio_paths, desc="Generating spectrograms")):
            try:
                # Load audio
                audio = self.load_audio(path)

                # Generate spectrogram
                mel_spec = self.generate_spectrogram(audio)

                # Normalize
                mel_spec = self.normalize_spectrogram(mel_spec)

                # Pad/truncate
                mel_spec = self.pad_or_truncate(mel_spec)

                # Add channel dimension
                mel_spec = np.expand_dims(mel_spec, axis=-1)

                spectrograms.append(mel_spec)

            except Exception as e:
                failed_indices.append(idx)

        if failed_indices:
            print(f"Warning: Failed to process {len(failed_indices)} audio files")

        spectrograms = np.array(spectrograms)
        return spectrograms, failed_indices


class SegmentedSpectrogramGenerator:
    """Generate Mel spectrograms from audio segments (3-second clips)."""

    def __init__(self, sample_rate: int = 22050, n_mels: int = 128, segment_duration: float = 3.0):
        """
        Initialize SegmentedSpectrogramGenerator.

        Args:
            sample_rate: Sample rate for audio (default: 22050)
            n_mels: Number of Mel bins (default: 128)
            segment_duration: Duration of each segment in seconds (default: 3.0)
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.segment_duration = segment_duration
        self.segment_samples = int(segment_duration * sample_rate)

    def load_audio(self, audio_path: str) -> np.ndarray:
        """
        Load audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Audio time series

        Raises:
            RuntimeError: If audio cannot be loaded
        """
        try:
            audio, _ = librosa.load(
                audio_path,
                sr=self.sample_rate,
                mono=True
            )
            return audio
        except Exception as e:
            raise RuntimeError(f"Failed to load audio {audio_path}: {str(e)}")

    def segment_audio(self, audio: np.ndarray) -> list:
        """
        Segment audio into fixed-duration clips.

        Args:
            audio: Audio time series

        Returns:
            List of audio segments
        """
        segments = []
        
        # Ensure audio is at least one segment long
        if len(audio) < self.segment_samples:
            segments.append(audio)
        else:
            # Extract non-overlapping segments
            for start in range(0, len(audio) - self.segment_samples + 1, self.segment_samples):
                end = start + self.segment_samples
                segment = audio[start:end]
                
                # Ensure segment is exactly the right length
                if len(segment) == self.segment_samples:
                    segments.append(segment)
        
        return segments

    def generate_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Generate Mel spectrogram from audio segment.

        Args:
            audio: Audio time series (segment)

        Returns:
            Mel spectrogram in dB scale (n_mels, time_steps)
        """
        if audio is None or len(audio) == 0:
            raise ValueError("Audio array is empty")

        try:
            # Compute Mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sample_rate,
                n_mels=self.n_mels
            )

            # Convert to dB scale
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

            # Normalize: standardization instead of min-max
            mel_spec_normalized = (mel_spec_db - mel_spec_db.mean()) / (mel_spec_db.std() + 1e-6)

            return mel_spec_normalized

        except Exception as e:
            raise ValueError(f"Spectrogram generation failed: {str(e)}")

    def pad_spectrogram(self, mel_spec: np.ndarray, target_time_steps: int = 44) -> np.ndarray:
        """
        Pad spectrogram to fixed time steps (for 3-second segments).

        Args:
            mel_spec: Mel spectrogram (n_mels, time_steps)
            target_time_steps: Target number of time steps (default: 44 for 3-second segments)

        Returns:
            Padded spectrogram (n_mels, target_time_steps)
        """
        current_time_steps = mel_spec.shape[1]

        if current_time_steps < target_time_steps:
            # Pad with zeros
            padding = target_time_steps - current_time_steps
            mel_spec = np.pad(mel_spec, ((0, 0), (0, padding)), mode='constant')
        elif current_time_steps > target_time_steps:
            # Truncate
            mel_spec = mel_spec[:, :target_time_steps]

        return mel_spec

    def batch_generate_segmented(self, audio_paths: list, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, list]:
        """
        Generate spectrograms from segmented audio files.

        Args:
            audio_paths: List of audio file paths
            labels: Array of genre labels (one per audio file)

        Returns:
            Tuple of (spectrograms, labels, failed_indices)
                - spectrograms: Array of shape (n_segments, n_mels, time_steps, 1)
                - labels: Expanded labels (one per segment)
                - failed_indices: Indices of failed files
        """
        all_spectrograms = []
        all_labels = []
        failed_indices = []

        for idx, path in enumerate(tqdm(audio_paths, desc="Generating segmented spectrograms")):
            try:
                # Load audio
                audio = self.load_audio(path)

                # Segment audio into 3-second clips
                segments = self.segment_audio(audio)

                # Generate spectrogram for each segment
                for segment in segments:
                    try:
                        # Generate spectrogram
                        mel_spec = self.generate_spectrogram(segment)

                        # Pad to fixed size
                        mel_spec = self.pad_spectrogram(mel_spec)

                        # Add channel dimension
                        mel_spec = np.expand_dims(mel_spec, axis=-1)

                        all_spectrograms.append(mel_spec)
                        all_labels.append(labels[idx])

                    except Exception as e:
                        continue  # Skip failed segments

            except Exception as e:
                failed_indices.append(idx)

        if failed_indices:
            print(f"Warning: Failed to process {len(failed_indices)} audio files")

        spectrograms = np.array(all_spectrograms)
        labels_expanded = np.array(all_labels)

        print(f"Generated {len(all_spectrograms)} segments from {len(audio_paths)} files")

        return spectrograms, labels_expanded, failed_indices


class CNNModel:
    """CNN-based model for music genre classification."""

    def __init__(self, num_genres: int = 10):
        """
        Initialize CNNModel.

        Args:
            num_genres: Number of musical genres (default: 10)
        """
        self.num_genres = num_genres
        self.model = None
        self.history = None

    def build_model(self, input_shape: Tuple[int, int, int]) -> keras.Model:
        """
        Build improved CNN architecture.

        Args:
            input_shape: Input shape (height, width, channels)

        Returns:
            Compiled Keras model
        """
        model = keras.Sequential([
            # Block 1: 32 filters
            layers.Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape, padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Block 2: 64 filters
            layers.Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Block 3: 128 filters
            layers.Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Block 4: 256 filters
            layers.Conv2D(256, kernel_size=(3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Global Average Pooling
            layers.GlobalAveragePooling2D(),

            # Dense layers
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),

            # Output layer
            layers.Dense(self.num_genres, activation='softmax')
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model
        return model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 20,
        batch_size: int = 16,
        verbose: int = 1
    ) -> keras.callbacks.History:
        """
        Train the CNN model.

        Args:
            X_train: Training spectrogram data
            y_train: Training labels (one-hot encoded)
            X_val: Validation spectrogram data
            y_val: Validation labels (one-hot encoded)
            epochs: Number of training epochs (default: 20)
            batch_size: Batch size (default: 16)
            verbose: Verbosity level (default: 1)

        Returns:
            Training history

        Raises:
            RuntimeError: If model is not built
        """
        if self.model is None:
            raise RuntimeError("Model not built. Call build_model first.")

        print("\nTraining CNN model...")
        
        # Early stopping to prevent overfitting
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,  # Stop if val_accuracy doesn't improve for 5 epochs
            restore_best_weights=True,
            verbose=1
        )
        
        self.history = self.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=verbose
        )

        return self.history

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model on test set.

        Args:
            X_test: Test spectrogram data
            y_test: Test labels (one-hot encoded)

        Returns:
            Dictionary with test results

        Raises:
            RuntimeError: If model is not trained
        """
        if self.model is None:
            raise RuntimeError("Model not built. Call build_model first.")

        print("\nEvaluating CNN model...")
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)

        # Get predictions
        y_pred_proba = self.model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        y_test_labels = np.argmax(y_test, axis=1)

        results = {
            "accuracy": test_accuracy,
            "loss": test_loss,
            "predictions": y_pred,
            "true_labels": y_test_labels,
            "probabilities": y_pred_proba
        }

        return results

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on new data.

        Args:
            X: Spectrogram data

        Returns:
            Tuple of (predictions, probabilities)

        Raises:
            RuntimeError: If model is not trained
        """
        if self.model is None:
            raise RuntimeError("Model not trained.")

        probabilities = self.model.predict(X, verbose=0)
        predictions = np.argmax(probabilities, axis=1)

        return predictions, probabilities

    def save(self, model_path: str) -> None:
        """
        Save trained model.

        Args:
            model_path: Path to save model

        Raises:
            RuntimeError: If model is not trained
        """
        if self.model is None:
            raise RuntimeError("Model not trained.")

        import os
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        self.model.save(model_path)
        print(f"Model saved to {model_path}")

    def load(self, model_path: str) -> None:
        """
        Load pre-trained model.

        Args:
            model_path: Path to model file
        """
        self.model = keras.models.load_model(model_path)
        print(f"Model loaded from {model_path}")

    @staticmethod
    def get_model_summary() -> str:
        """Get model architecture summary."""
        return "CNN with 4 Conv2D blocks, BatchNorm, Dropout, GlobalAvgPooling, and Dense layers"
