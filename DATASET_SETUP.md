# Dataset Setup Guide

This guide explains how to organize your audio files for the Audio Source Classification pipeline.

## 📁 Folder Structure Requirements

The pipeline expects a specific directory structure:

```
dataset/
├── class_name_1/
│   ├── audio_file_1.wav
│   ├── audio_file_2.wav
│   ├── audio_file_3.wav
│   └── ...
├── class_name_2/
│   ├── audio_file_1.wav
│   ├── audio_file_2.wav
│   └── ...
└── class_name_n/
    └── ...
```

## ✅ Requirements

1. **Location**: Create a `dataset/` folder in the project root (same directory as `main.py`)
2. **File Format**: Only `.wav` files are processed (case-insensitive: `.WAV` also works)
3. **Class Folders**: Each class must be in its own folder
4. **Class Names**: Folder names become class names (e.g., `freesound/` → class `freesound`)
5. **Sample Count**: Minimum 10-20 files per class recommended (more is better)
6. **Audio Duration**: No maximum duration limit (longer files are fine)
7. **Sample Rate**: Can be any sample rate (automatically resampled to 22050 Hz)
8. **Channels**: Can be mono or stereo (automatically converted to mono)

## 📋 Example Setups

### Example 1: Source Classification (Your Original Goal)

```
dataset/
├── freesound/
│   ├── ambient_1.wav
│   ├── ambient_2.wav
│   ├── music_1.wav
│   └── ... (30-50 files)
└── soundbible/
    ├── animal_1.wav
    ├── animal_2.wav
    ├── footstep_1.wav
    └── ... (30-50 files)
```

### Example 2: Music Genre Classification

```
dataset/
├── rock/
│   ├── rock_song_1.wav
│   ├── rock_song_2.wav
│   └── ...
├── pop/
│   ├── pop_song_1.wav
│   ├── pop_song_2.wav
│   └── ...
├── jazz/
│   └── ...
├── classical/
│   └── ...
└── electronic/
    └── ...
```

### Example 3: Environmental Sound Classification

```
dataset/
├── urban/
│   ├── traffic_1.wav
│   ├── construction_1.wav
│   ├── siren_1.wav
│   └── ...
├── nature/
│   ├── birds_1.wav
│   ├── wind_1.wav
│   ├── rain_1.wav
│   └── ...
├── indoor/
│   ├── keyboard_1.wav
│   ├── door_slam_1.wav
│   └── ...
└── speech/
    ├── voice_1.wav
    ├── conversation_1.wav
    └── ...
```

## 🔄 Automatic Class Detection

The pipeline automatically:

1. **Scans the `dataset/` folder** for subdirectories
2. **Extracts class names** from folder names (alphabetically sorted)
3. **Finds all `.wav` files** in each class folder
4. **Balances classes** by sampling equal numbers from each
5. **Creates numeric labels** (0, 1, 2, ... for n classes)

### Class Label Mapping Example

```
Folders found:     freesound/,  soundbible/
Class names:       ['freesound', 'soundbible']
Numeric labels:    0=freesound,  1=soundbible
```

## 📊 Balancing Behavior

The pipeline **automatically balances** your dataset:

- If one class has 50 files and another has 30, it samples 30 from each
- The smallest class determines the final dataset size
- This prevents bias toward overrepresented classes

**Example:**
```
Before balancing:
  freesound: 100 files
  soundbible: 30 files
  Total: 130 files

After balancing:
  freesound: 30 files (sampled randomly)
  soundbible: 30 files
  Total: 60 files

Train/Test split (80/20):
  Train: 48 files (24 from each class)
  Test: 12 files (6 from each class)
```

## 🎵 Audio File Guidelines

### Recommended Specifications

- **Sample Rate**: Any (will be converted to 22050 Hz)
- **Channels**: Any (will be converted to mono)
- **Bit Depth**: 16-bit or higher recommended
- **Duration**: 1-30 seconds per file works well
- **Format**: `.wav` (WAV container, any codec)

### Acceptable Audio Files

✅ **These will work fine:**
- `sound_1.wav` - Simple mono WAV
- `music.wav` - Stereo WAV (converted to mono)
- `RECORDING.WAV` - Uppercase extension (supported)
- `effect_44100Hz.wav` - High sample rate (resampled)
- Long audio files (full songs, podcasts, etc.)

❌ **These will be skipped:**
- `audio.mp3` - MP3 files (not supported)
- `file.m4a` - M4A files (not supported)
- `sample.ogg` - OGG files (not supported)
- `corrupt.wav` - Corrupted/invalid WAV files
- Hidden files (starting with `.`)

## 🚀 Step-by-Step Setup

### Option 1: Manual Organization

1. Create `dataset/` folder in project root
2. Create subfolders for each class (e.g., `dataset/freesound/`, `dataset/soundbible/`)
3. Move/copy your audio files into appropriate class folders
4. Run `python main.py`

### Option 2: Using Python Script

```python
import shutil
from pathlib import Path

# Create dataset structure
dataset_root = Path("dataset")

# Create class folders
classes = ["class_1", "class_2", "class_3"]
for class_name in classes:
    (dataset_root / class_name).mkdir(parents=True, exist_ok=True)

# Copy audio files to appropriate folders
# Example: copy audio files from your source directories
shutil.copy("source_folder/audio1.wav", "dataset/class_1/")
```

### Option 3: Symbolic Links (For Large Collections)

```bash
# Windows (PowerShell as Admin)
New-Item -ItemType SymbolicLink -Path "dataset/class_1" -Target "D:\audio_library\class_1"

# macOS/Linux
ln -s /path/to/audio/class_1 dataset/class_1
```

## 📈 Recommended Dataset Sizes

### Minimum (basic classification)
```
Per class: 10-20 files
Total: 20-60 files
Expected accuracy: 70-80%
```

### Good (reliable classification)
```
Per class: 50-100 files
Total: 100-300 files
Expected accuracy: 85-95%
```

### Excellent (robust classification)
```
Per class: 200+ files
Total: 600+ files
Expected accuracy: 95%+
```

## 🔧 Verifying Your Setup

### Check 1: Folder Structure

```
audio_project/
├── dataset/                    ✅ EXISTS?
│   ├── class_1/               ✅ HAS .wav FILES?
│   ├── class_2/               ✅ HAS .wav FILES?
│   └── class_n/               ✅ HAS .wav FILES?
└── main.py
```

### Check 2: File Count

```bash
# Windows PowerShell
(Get-ChildItem dataset -Recurse -Filter "*.wav").Count  # Should show total count

# macOS/Linux
find dataset -name "*.wav" | wc -l  # Should show total count
```

### Check 3: Dry Run

```bash
# List what the pipeline will find:
python -c "from pathlib import Path; [print(f, len(list(Path(f).glob('*.wav')))) for f in sorted(Path('dataset').iterdir()) if f.is_dir()]"
```

## ⚠️ Common Issues

### Issue: "No class folders found in dataset"

**Problem**: The `dataset/` folder doesn't exist or doesn't contain subdirectories

**Solution**:
```bash
# Create dataset folder
mkdir dataset

# Inside dataset, create class folders
mkdir dataset/class_1
mkdir dataset/class_2
```

### Issue: "No .wav files found in class_X"

**Problem**: No `.wav` files in the class folder

**Solution**:
1. Check file extensions (case matters: `.wav` vs `.WAV`)
2. Verify files are not corrupted: `ffprobe audio.wav`
3. Move `.mp3` files to `.wav`: Convert using ffmpeg

```bash
# Convert MP3 to WAV using ffmpeg
ffmpeg -i input.mp3 -acodec pcm_s16le -ar 22050 output.wav
```

### Issue: "Failed to load audio X"

**Problem**: One or more audio files couldn't be loaded

**Solution**:
1. Check file integrity: `ffprobe corrupted_file.wav`
2. Convert problematic files: `ffmpeg -i bad.wav -codec copy good.wav`
3. Try tools like Audacity to export as standard WAV

## 📝 Audio Format Conversion

### Convert Multiple MP3s to WAV

```bash
# Using ffmpeg (install: https://ffmpeg.org/download.html)
for file in *.mp3; do
    ffmpeg -i "$file" -acodec pcm_s16le -ar 22050 "${file%.mp3}.wav"
done
```

### Convert Multiple M4A to WAV

```bash
for file in *.m4a; do
    ffmpeg -i "$file" -acodec pcm_s16le -ar 22050 "${file%.m4a}.wav"
done
```

### Batch Resample All WAVs to 22050 Hz

```bash
for file in *.wav; do
    ffmpeg -i "$file" -acodec pcm_s16le -ar 22050 "resampled_$file"
done
```

## 🎯 Best Practices

1. **Use descriptive folder names**: `urban_sounds` instead of `class_1`
2. **Organize audio by source**: Each folder should represent one distinct category
3. **Use adequate samples**: 50+ per class for good results
4. **Keep files small**: For processing speed, 10-30 second audio clips are ideal
5. **Document your sources**: Note where audio came from for reproducibility
6. **Check audio quality**: Ensure files aren't heavily compressed
7. **Consistent format**: Try to keep all files as standard PCM WAV

## 📊 Expected Output After Setup

After running `python main.py`, you should see:

```
[STEP 1] Loading Dataset from Folder Structure
--------
Found 3 classes: ['class_1', 'class_2', 'class_3']
  class_1: 50 files
  class_2: 50 files
  class_3: 50 files

Balancing dataset...
  Sampling 50 files per class...

Loaded 150 audio files
```

If you don't see this, check the troubleshooting section above.

## 🤔 FAQ

**Q: Can I have different numbers of files per class?**
A: Yes! The pipeline automatically balances by sampling equal numbers, so imbalanced datasets are handled automatically.

**Q: What's the maximum file duration?**
A: No hard limit—feature extraction works on files of any length. Longer files may take more processing time.

**Q: Can I add files after training?**
A: Yes! Just add new `.wav` files to the class folders and re-run `python main.py` to retrain.

**Q: Will the order of files matter?**
A: No, the pipeline randomizes file selection and data splits.

**Q: Can I use stereo audio?**
A: Yes, it's automatically converted to mono.

**Q: How are class names ordered?**
A: Alphabetically sorted. If you have `['zebra', 'apple']` folders, labels will be `apple=0, zebra=1`.

---

For more information, see [README.md](README.md).
