# Voice-Gender-Recognition-DSP

A MATLAB-based real-time voice gender recognition and audio signal processing demo. The project includes microphone/file input, waveform display, spectrum and spectrogram visualization, F0-based decision, SVM-based decision, and optional noise addition/denoising experiments.

## Features

- Real-time microphone acquisition and file playback
- Time-domain waveform, frequency spectrum and spectrogram display
- Pitch/F0 estimation and threshold-based gender decision
- MFCC + delta + delta-delta feature extraction
- SVM training script for male/female voice classification
- Optional noise addition and denoising demo
- MATLAB GUI implementation for course/project demonstration

## Project structure

```text
Voice-Gender-Recognition-DSP/
├── README.md
├── LICENSE
├── .gitignore
├── matlab/
│   ├── RealTimeVoiceApp.m
│   ├── RealTimeVoiceApp_Noise.m
│   ├── train_gender_svm.m
│   ├── run_app.m
│   └── run_noise_app.m
├── data/
│   ├── male/
│   └── female/
├── models/
│   ├── README.md
│   └── gender_svm.mat
└── docs/
    └── open_source_notes.md
```

## Quick start

Open MATLAB, switch to the repository root, and run:

```matlab
addpath("matlab");
app = RealTimeVoiceApp;
```

For the noise/denoising version:

```matlab
addpath("matlab");
app = RealTimeVoiceApp_Noise;
```

## Training

Prepare your dataset:

```text
data/
├── male/
└── female/
```

Then run:

```matlab
addpath("matlab");
train_gender_svm;
```

The script saves the trained MATLAB model to:

```text
models/gender_svm.mat
```

## Pretrained model

This open-source package includes a lightweight pretrained MATLAB SVM model:

```text
models/gender_svm.mat
```

The raw voice recordings are not included. To retrain the classifier, place your own recordings in `data/male/` and `data/female/`, then run `matlab/train_gender_svm.m`.

## License

MIT License.
