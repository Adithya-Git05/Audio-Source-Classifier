# Music Genre Classifier

Classifies audio files into 10 genres using either a Random Forest or a CNN. Built for the GTZAN dataset but works with any folder-organised WAV collection.

Supported genres: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock.

---

## How it works

There are three approaches, each a tradeoff between speed, accuracy, and data requirements.

### Random Forest (Approach 1)

Extracts 184 handcrafted features from each file and feeds them into a Random Forest classifier.

Features extracted per file:
- 40 MFCCs — spectral shape, similar to how humans perceive sound
- 12 Chroma bins — pitch class distribution, useful for harmonic content
- Spectral centroid and bandwidth — brightness and frequency spread
- Zero crossing rate and RMS energy — noisiness and loudness
- 128 Mel spectrogram means — fine-grained frequency detail

All time-varying features are summarised by their mean across the track, giving a fixed 184-dim vector per file.

Good starting point. Fast to train, interpretable, and works fine with limited data (50+ files per genre). The feature importance plot will tell you which acoustic properties actually distinguish your genres.

### CNN on full spectrograms (Approach 2)

Converts each file to a Mel spectrogram, resizes it to (128, 130, 1), and passes it through a 4-block CNN.

```
Conv2D(32) → ReLU → MaxPool → Dropout
Conv2D(64) → ReLU → MaxPool → Dropout
Conv2D(128) → ReLU → MaxPool → Dropout
Conv2D(256) → ReLU → MaxPool → Dropout
→ GlobalAveragePooling
→ Dense(256) → Dense(128) → Dense(10, softmax)
```

The CNN learns its own features from the image rather than relying on handcrafted ones. In practice though, with only ~1000 files it tends to overfit — you'll see training accuracy climb while validation accuracy stalls around 33%. That's the motivation for Approach 3.

### CNN on 3-second segments (Approach 3, recommended)

Same CNN architecture, but each 30-second file is split into 10 non-overlapping 3-second clips before training. Each clip inherits its parent file's genre label.

This turns 1000 files into ~10,000 training samples, which is usually enough for the CNN to actually generalise. Expected accuracy jumps from ~33% to 70–80%. Training takes longer (~15–30 min on GPU) but the model ends up meaningfully better.

At inference time, the song is segmented the same way, predictions are averaged across segments, and the highest average probability wins.

---

## Project structure

```
audio_project/
├── dataset/                  # WAV files organised by genre folder
│   ├── blues/
│   ├── classical/
│   └── ...
├── src/
│   ├── data_loader.py        # loads dataset, balances class sizes
│   ├── feature_extraction.py # 184-feature extraction pipeline
│   ├── cnn_model.py          # spectrogram generation + CNN definition
│   ├── train.py              # Random Forest training + evaluation
│   └── utils.py              # plotting helpers, model save/load
├── models/                   # saved .pkl and .h5 files
├── outputs/                  # confusion matrices, training curves, etc.
├── main.py                   # run Random Forest
├── train_cnn.py              # run CNN (full song)
├── train_cnn_segmented.py    # run CNN (3-second segments)
├── compare_models.py         # compare all three side by side
└── requirements.txt
```

---

## Setup

```bash
cd audio_project
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Organise your dataset like this — class names come from folder names:

```
dataset/
├── blues/
│   ├── blues.00001.wav
│   └── ...
├── rock/
│   └── ...
```

Only `.wav` files are processed. Audio is automatically resampled to 22050 Hz mono. If class sizes are unequal, the loader balances them by downsampling the larger classes.

---

## Running

**Random Forest** (fastest, good baseline):
```bash
python main.py
```

**CNN on full songs**:
```bash
python train_cnn.py
```

**CNN on 3-second segments** (recommended if you have ~1000 files):
```bash
python train_cnn_segmented.py
```

**Compare all three**:
```bash
python compare_models.py
```

Recommended order: start with `main.py` to get a baseline, then try `train_cnn_segmented.py` if you want better CNN performance.

---

## Outputs

| File | What it shows |
|---|---|
| `confusion_matrix.png` | RF per-genre accuracy |
| `cnn_confusion_matrix.png` | CNN (full song) per-genre accuracy |
| `cnn_confusion_matrix_segmented.png` | CNN (segmented) per-genre accuracy |
| `feature_importance.png` | Top 20 features ranked by RF importance |
| `cnn_training_history.png` | Training vs validation loss/accuracy curves |
| `spectrogram_examples.png` | Sample Mel spectrograms from the dataset |
| `model_comparison.png` | RF vs CNN accuracy side by side |
| `classification_report.txt` | Precision/recall/F1 per genre (RF) |

---

## Making predictions

**Random Forest:**
```python
import numpy as np
import librosa
from src.utils import ModelSaver
from src.feature_extraction import FeatureExtractor

model = ModelSaver.load_model("models/audio_classifier.pkl")
audio, sr = librosa.load("test.wav", sr=22050, mono=True)
features = FeatureExtractor(sample_rate=22050).extract_features(audio).reshape(1, -1)

genre_names = ["blues", "classical", "country", "disco", "hiphop",
               "jazz", "metal", "pop", "reggae", "rock"]
pred = model.predict(features)[0]
conf = model.predict_proba(features)[0].max()
print(f"{genre_names[pred]} ({conf:.0%})")
```

**CNN (segmented):**
```python
import numpy as np
from src.cnn_model import SegmentedSpectrogramGenerator, CNNModel

cnn = CNNModel(num_genres=10)
cnn.load("models/cnn_genre_classifier_segmented.h5")
seg_gen = SegmentedSpectrogramGenerator(sample_rate=22050, segment_duration=3.0)

audio = seg_gen.load_audio("test.wav")
spectrograms = np.array([
    np.expand_dims(seg_gen.pad_spectrogram(seg_gen.generate_spectrogram(seg)), -1)
    for seg in seg_gen.segment_audio(audio)
])

avg = np.mean(cnn.model.predict(spectrograms, verbose=0), axis=0)
genre_names = ["blues", "classical", "country", "disco", "hiphop",
               "jazz", "metal", "pop", "reggae", "rock"]
print(f"{genre_names[np.argmax(avg)]} ({avg.max():.0%})")
```

---

## Customisation

**Change number of RF trees** — edit `main.py`:
```python
ModelTrainer(n_estimators=200, random_state=42)
```

**Change segment duration** — edit `train_cnn_segmented.py`:
```python
SegmentedSpectrogramGenerator(sample_rate=22050, segment_duration=5.0)
```

Shorter segments = more samples but less musical context. 3 seconds is a reasonable default; 5 seconds works better if your genres have slow-developing characteristics.

**Change spectrogram resolution** — edit `src/cnn_model.py`:
```python
librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=256, n_fft=2048, hop_length=512)
```

---

## Rough performance expectations

| Model | Accuracy | Training time | Notes |
|---|---|---|---|
| Random Forest | 75–90% | < 1 min | CPU only, highly interpretable |
| CNN (full song) | ~33% | 5–10 min (GPU) | Overfits with small datasets |
| CNN (segmented) | 70–80% | 15–30 min (GPU) | Recommended for ~1000-file datasets |

Blues/rock and jazz/blues confusion is common — those genres share acoustic characteristics. Check the confusion matrix to see where your specific dataset struggles.

---

## Troubleshooting

**No .wav files found** — check that your folder structure matches `dataset/genre/file.wav` exactly.

**CNN accuracy stuck near 33%** (random chance for 10 classes) — switch to `train_cnn_segmented.py`. Full-song CNN needs significantly more data than GTZAN provides.

**Memory errors during CNN training** — reduce batch size in `train_cnn.py` or lower `n_mels` from 128 to 64.

**Random Forest accuracy low** — blues/rock and jazz/blues pairs are genuinely hard to separate. More data per class (100+) helps. Check `feature_importance.png` to see if the model is latching onto useful features.

---

## Dependencies

- `librosa` — audio loading and feature extraction
- `scikit-learn` — Random Forest, metrics, train/test split
- `tensorflow` — CNN training and inference
- `numpy`, `matplotlib` — numerics and visualisation
- `tqdm` — progress bars

See `requirements.txt` for pinned versions.
