"""
Feature extraction module for audio classification.
Extracts MFCC, Chroma, Spectral Centroid, and Zero Crossing Rate features.
"""

from typing import Tuple

import librosa
import numpy as np
from tqdm import tqdm


class FeatureExtractor:
    """Extract audio features from time series."""

    def __init__(self, sample_rate: int = 16000, n_mfcc: int = 13):
        """
        Initialize FeatureExtractor.

        Args:
            sample_rate: Sample rate of audio (default: 16000)
            n_mfcc: Number of MFCC coefficients (default: 13)
        """
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc

    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract all features from a single audio sample.

        Args:
            audio: Audio time series

        Returns:
            Feature vector of shape (feature_dim,)
                Aggregated using mean and std across time

        Raises:
            ValueError: If audio is empty or invalid
        """
        if audio is None or len(audio) == 0:
            raise ValueError("Audio array is empty")

        try:
            features = []

            # MFCC (13 coefficients)
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=self.sample_rate,
                n_mfcc=self.n_mfcc
            )
            features.extend([mfcc.mean(axis=1), mfcc.std(axis=1)])

            # Chroma (12 bins)
            chroma = librosa.feature.chroma_stft(y=audio, sr=self.sample_rate)
            features.extend([chroma.mean(axis=1), chroma.std(axis=1)])

            # Spectral Centroid
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)
            features.extend([spectral_centroid.mean(), spectral_centroid.std()])

            # Zero Crossing Rate
            zcr = librosa.feature.zero_crossing_rate(y=audio)
            features.extend([zcr.mean(), zcr.std()])

            # Flatten all features
            feature_vector = np.concatenate([
                f.flatten() if isinstance(f, np.ndarray) else np.array([f])
                for f in features
            ])

            return feature_vector

        except Exception as e:
            raise ValueError(f"Feature extraction failed: {str(e)}")

    def extract_batch(self, audio_batch: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Extract features from multiple audio samples.

        Args:
            audio_batch: Array of audio samples (n_samples, max_samples)

        Returns:
            Tuple of (features, feature_dimension)
                - features: Array of shape (n_samples, feature_dimension)
                - feature_dimension: Number of features per sample

        Raises:
            ValueError: If no valid features could be extracted
        """
        features_list = []
        failed_count = 0

        for idx, audio in enumerate(tqdm(audio_batch, desc="Extracting features")):
            try:
                features = self.extract_features(audio)
                features_list.append(features)
            except ValueError:
                failed_count += 1
                # Use zero vector for failed samples (to maintain alignment)
                features_list.append(np.zeros(self._get_feature_dimension()))

        if not features_list:
            raise ValueError("No features could be extracted")

        if failed_count > 0:
            print(f"Warning: Failed to extract features for {failed_count} samples")

        X = np.array(features_list)
        feature_dim = X.shape[1]

        return X, feature_dim

    def _get_feature_dimension(self) -> int:
        """
        Calculate expected feature dimension.

        Returns:
            Expected number of features
        """
        # MFCC: 13 * 2 (mean + std)
        # Chroma: 12 * 2 (mean + std)
        # Spectral Centroid: 2 (mean + std)
        # Zero Crossing Rate: 2 (mean + std)
        return (self.n_mfcc * 2) + (12 * 2) + 2 + 2
