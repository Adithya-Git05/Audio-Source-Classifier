"""
Data loading module for folder-based audio classification.
Supports multiple audio classes organized in folder structure.
"""

import os
from pathlib import Path
from typing import Tuple, List, Dict
import random

import librosa
import numpy as np
from tqdm import tqdm


class DataLoader:
    """Load and preprocess audio files from folder structure."""

    def __init__(self, sample_rate: int = 22050):
        """
        Initialize DataLoader.

        Args:
            sample_rate: Target sample rate for audio files (default: 22050)
        """
        self.sample_rate = sample_rate

    def load_audio(self, audio_path: str) -> np.ndarray:
        """
        Load and preprocess audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Audio time series as numpy array (mono)

        Raises:
            RuntimeError: If audio file cannot be loaded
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

    def load_dataset(self, dataset_path: str, balance: bool = True) -> Tuple[List[str], np.ndarray, Dict[str, int], List[str]]:
        """
        Load dataset from folder structure.
        
        Expected structure:
            dataset_path/
                class_1/
                    audio1.wav
                    audio2.wav
                class_2/
                    audio1.wav
                    audio2.wav

        Args:
            dataset_path: Path to dataset root directory
            balance: If True, balance classes by sampling equal number of files per class

        Returns:
            Tuple of (audio_paths, labels, class_mapping, class_names)
                - audio_paths: List of audio file paths
                - labels: Numpy array of encoded label indices
                - class_mapping: Dict mapping class names to indices
                - class_names: List of class names in order

        Raises:
            RuntimeError: If dataset structure is invalid or no audio files found
        """
        dataset_path = Path(dataset_path)
        
        if not dataset_path.exists():
            raise RuntimeError(f"Dataset path does not exist: {dataset_path}")

        # Find all class folders
        class_folders = [d for d in dataset_path.iterdir() if d.is_dir() and not d.name.startswith('.')]
        
        if not class_folders:
            raise RuntimeError(f"No class folders found in {dataset_path}")

        class_names = sorted([d.name for d in class_folders])
        class_mapping = {name: idx for idx, name in enumerate(class_names)}

        print(f"Found {len(class_names)} classes: {class_names}")

        # Load audio files per class
        class_audio_files: Dict[str, List[str]] = {cls: [] for cls in class_names}
        
        for class_folder in class_folders:
            class_name = class_folder.name
            wav_files = list(class_folder.glob("*.wav"))
            
            if not wav_files:
                print(f"Warning: No .wav files found in {class_folder}")
                continue
            
            class_audio_files[class_name] = [str(f) for f in wav_files]
            print(f"  {class_name}: {len(wav_files)} files")

        # Balance dataset if requested
        if balance:
            print("\nBalancing dataset...")
            min_files = min(len(files) for files in class_audio_files.values() if files)
            print(f"  Sampling {min_files} files per class...")
            
            for class_name in class_names:
                if class_audio_files[class_name]:
                    class_audio_files[class_name] = random.sample(
                        class_audio_files[class_name],
                        min(min_files, len(class_audio_files[class_name]))
                    )

        # Compile final lists
        audio_paths = []
        labels = []
        
        for class_name in class_names:
            for audio_path in class_audio_files[class_name]:
                audio_paths.append(audio_path)
                labels.append(class_mapping[class_name])

        labels = np.array(labels)

        print(f"\nLoaded {len(audio_paths)} audio files")
        print("Class distribution:")
        for class_name in class_names:
            count = np.sum(labels == class_mapping[class_name])
            print(f"  {class_name}: {count} files")

        return audio_paths, labels, class_mapping, class_names

    def load_audio_batch(self, audio_paths: List[str]) -> Tuple[List[np.ndarray], List[int]]:
        """
        Load multiple audio files.

        Args:
            audio_paths: List of audio file paths

        Returns:
            Tuple of (audio_data, failed_indices)
                - audio_data: List of audio arrays
                - failed_indices: Indices of files that failed to load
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

        return audio_data, failed_indices
