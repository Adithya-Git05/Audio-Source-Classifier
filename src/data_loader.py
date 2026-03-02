"""
Data loading module for MUSAN dataset from Hugging Face.
"""

import os
from typing import Tuple, List

import librosa
import numpy as np
from tqdm import tqdm


class DataLoader:
    """Load and preprocess MUSAN dataset."""

    def __init__(self, max_duration: float = 2.0, sample_rate: int = 16000):
        """
        Initialize DataLoader.

        Args:
            max_duration: Maximum audio duration in seconds (default: 2.0)
            sample_rate: Target sample rate for audio files (default: 16000)
        """
        self.max_duration = max_duration
        self.sample_rate = sample_rate
        self.max_samples = int(max_duration * sample_rate)

    def load_dataset(self) -> Tuple[List[str], List[str], List[int]]:
        """
        Load MUSAN dataset from Hugging Face with manual path handling.

        Returns:
            Tuple of (audio_paths, labels, label_indices)
                - audio_paths: List of audio file paths
                - labels: List of label strings ("free-sound" or "sound-bible")
                - label_indices: List of encoded label indices

        Raises:
            RuntimeError: If dataset fails to load or has unexpected structure
        """
        try:
            print("Loading MUSAN dataset from Hugging Face...")
            # Download dataset files without automatic processing
            from huggingface_hub import snapshot_download
            
            repo_dir = snapshot_download(
                repo_id="FluidInference/musan",
                repo_type="dataset",
                cache_dir=os.path.expanduser("~/.cache/huggingface/datasets")
            )

            audio_paths = []
            labels = []
            label_encoding = {"free-sound": 0, "sound-bible": 1}

            # Manually walk through the downloaded directory structure
            print(f"\nSearching for audio files in {repo_dir}...")
            for root, dirs, files in os.walk(repo_dir):
                for file in tqdm(files, desc=f"Processing {os.path.basename(root)}", leave=False):
                    if file.endswith('.wav'):
                        try:
                            full_path = os.path.join(root, file)
                            
                            # Determine label from directory structure
                            # Structure: .../noise/free-sound/... or .../noise/sound-bible/...
                            path_parts = full_path.replace("\\", "/").split("/")
                            label = None
                            
                            for i, part in enumerate(path_parts):
                                if part in label_encoding:
                                    label = part
                                    break
                            
                            if label is None:
                                continue

                            audio_paths.append(full_path)
                            labels.append(label)

                        except Exception as e:
                            continue

            if not audio_paths:
                raise RuntimeError("No valid audio files found in dataset")

            label_indices = [label_encoding[label] for label in labels]

            print(f"\nLoaded {len(audio_paths)} audio files")
            print(f"Class distribution: free-sound={labels.count('free-sound')}, "
                  f"sound-bible={labels.count('sound-bible')}")

            return audio_paths, labels, label_indices

        except Exception as e:
            raise RuntimeError(f"Failed to load dataset: {str(e)}")

    def load_audio(self, audio_path: str) -> np.ndarray:
        """
        Load and preprocess audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Audio time series as numpy array

        Raises:
            RuntimeError: If audio file cannot be loaded
        """
        try:
            audio, _ = librosa.load(
                audio_path,
                sr=self.sample_rate,
                mono=True,
                duration=self.max_duration
            )

            # Pad or truncate to max_samples
            if len(audio) < self.max_samples:
                audio = np.pad(audio, (0, self.max_samples - len(audio)))
            else:
                audio = audio[:self.max_samples]

            return audio

        except Exception as e:
            raise RuntimeError(f"Failed to load audio {audio_path}: {str(e)}")

    def load_audio_batch(self, audio_paths: List[str]) -> np.ndarray:
        """
        Load multiple audio files.

        Args:
            audio_paths: List of audio file paths

        Returns:
            Array of audio samples (n_samples, max_samples)
        """
        audio_data = []
        failed_indices = []

        for idx, path in enumerate(tqdm(audio_paths, desc="Loading audio files")):
            try:
                audio = self.load_audio(path)
                audio_data.append(audio)
            except RuntimeError:
                failed_indices.append(idx)

        if failed_indices:
            print(f"Warning: Failed to load {len(failed_indices)} audio files")

        if not audio_data:
            raise RuntimeError("No audio files could be loaded")

        return np.array(audio_data), failed_indices
