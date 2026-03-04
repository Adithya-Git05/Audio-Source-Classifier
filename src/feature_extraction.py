"""
Feature extraction module for audio classification.
Extracts comprehensive audio features directly from raw audio signals.
"""

from typing import Tuple, List

import librosa
import numpy as np
from tqdm import tqdm


class FeatureExtractor:
    """Extract audio features from time series."""

    def __init__(self, sample_rate: int = 22050):
        """
        Initialize FeatureExtractor.

        Args:
            sample_rate: Sample rate of audio (default: 22050)
        """
        self.sample_rate = sample_rate
        self.n_mfcc = 40
        self.n_mel = 128

    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract all features from a single audio sample.

        Features extracted (all mean values):
        - MFCC (40 coefficients)
        - Chroma (12 bins)
        - Spectral centroid (1)
        - Spectral bandwidth (1)
        - Zero crossing rate (1)
        - RMS energy (1)
        - Mel spectrogram (128 bins)
        
        Total: 184 features

        Args:
            audio: Audio time series

        Returns:
            Feature vector of shape (184,)

        Raises:
            ValueError: If audio is empty or invalid
        """
        if audio is None or len(audio) == 0:
            raise ValueError("Audio array is empty")

        try:
            features = []

            # 1. MFCC (40 coefficients) - mean
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=self.sample_rate,
                n_mfcc=self.n_mfcc
            )
            features.append(mfcc.mean(axis=1))

            # 2. Chroma (12 bins) - mean
            chroma = librosa.feature.chroma_stft(y=audio, sr=self.sample_rate)
            features.append(chroma.mean(axis=1))

            # 3. Spectral Centroid - mean
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)
            features.append(np.array([spectral_centroid.mean()]))

            # 4. Spectral Bandwidth - mean
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=self.sample_rate)
            features.append(np.array([spectral_bandwidth.mean()]))

            # 5. Zero Crossing Rate - mean
            zcr = librosa.feature.zero_crossing_rate(y=audio)
            features.append(np.array([zcr.mean()]))

            # 6. RMS Energy - mean
            rms = librosa.feature.rms(y=audio)
            features.append(np.array([rms.mean()]))

            # 7. Mel Spectrogram (128 bins) - mean
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sample_rate,
                n_mels=self.n_mel
            )
            features.append(mel_spec.mean(axis=1))

            # Flatten and concatenate all features
            feature_vector = np.concatenate(features)

            return feature_vector

        except Exception as e:
            raise ValueError(f"Feature extraction failed: {str(e)}")

    def extract_batch(self, audio_batch: List[np.ndarray]) -> Tuple[np.ndarray, int]:
        """
        Extract features from multiple audio samples.

        Args:
            audio_batch: List of audio samples (each is 1D array)

        Returns:
            Tuple of (features, feature_dimension)
                - features: Array of shape (n_samples, 184)
                - feature_dimension: Number of features per sample (184)

        Raises:
            ValueError: If no valid features could be extracted
        """
        features_list = []
        failed_count = 0

        for idx, audio in enumerate(tqdm(audio_batch, desc="Extracting features")):
            try:
                features = self.extract_features(audio)
                features_list.append(features)
            except ValueError as e:
                failed_count += 1
                # Use zero vector for failed samples
                features_list.append(np.zeros(self.get_feature_dimension()))

        if not features_list:
            raise ValueError("No features could be extracted")

        if failed_count > 0:
            print(f"Warning: Failed to extract features for {failed_count} samples")

        X = np.array(features_list)
        feature_dim = X.shape[1]

        return X, feature_dim

    @staticmethod
    def get_feature_dimension() -> int:
        """
        Get the expected feature dimension.

        Returns:
            Expected number of features (184)
        """
        # MFCC: 40
        # Chroma: 12
        # Spectral Centroid: 1
        # Spectral Bandwidth: 1
        # Zero Crossing Rate: 1
        # RMS Energy: 1
        # Mel Spectrogram: 128
        return 40 + 12 + 1 + 1 + 1 + 1 + 128

    @staticmethod
    def get_feature_names() -> List[str]:
        """
        Generate descriptive feature names for all 184 audio features.

        Returns:
            List of 184 feature names
        """
        feature_names = []

        # MFCC features (40)
        for i in range(40):
            feature_names.append(f"mfcc_{i:02d}")

        # Chroma features (12)
        chroma_notes = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        for note in chroma_notes:
            feature_names.append(f"chroma_{note}")

        # Spectral Centroid
        feature_names.append("spectral_centroid")

        # Spectral Bandwidth
        feature_names.append("spectral_bandwidth")

        # Zero Crossing Rate
        feature_names.append("zcr")

        # RMS Energy
        feature_names.append("rms_energy")

        # Mel Spectrogram features (128)
        for i in range(128):
            feature_names.append(f"mel_{i:03d}")

        return feature_names
