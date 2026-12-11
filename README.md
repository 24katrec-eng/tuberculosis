# TB Cough Research Pipeline

Research code for reproducible cough-audio experiments, built to run on Windows with PyTorch and an NVIDIA GPU when a CUDA-capable driver/device is available.

**Research boundary:** COUGHVID is useful for cough-audio preprocessing and experiments on labels it actually contains. It does not contain microbiologically confirmed TB labels, so this project never maps its COVID or symptom fields to TB. A TB classifier must wait for authorized CODA data, its data dictionary, and the documented reference standard. No clinical model weights or data are included here.

## 1. Install

Open PowerShell in this repository folder. Python 3.11–3.13 is a practical choice. Check the NVIDIA driver first:

```powershell
nvidia-smi
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch for **Windows + Pip + your selected CUDA version** using the current command from [PyTorch's official installer](https://pytorch.org/get-started/locally/). The CUDA choice must be compatible with the installed NVIDIA driver. Install PyTorch before the other requirements so pip does not replace it with a CPU-only build:

```powershell
# Paste the CUDA command produced by the official PyTorch selector here.
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
```

If `nvidia-smi` is unavailable or `CUDA: False`, install/update the NVIDIA driver and select the matching PyTorch build. The script falls back to CPU, but GPU training requires a CUDA-enabled PyTorch wheel and supported NVIDIA hardware.

FFmpeg is used to decode formats such as WebM when librosa's default decoder cannot read them. Install FFmpeg and ensure `ffmpeg` and `ffprobe` are on PATH.

## 2. Inspect COUGHVID

Download COUGHVID from the [official Zenodo record](https://zenodo.org/records/7024894), following its current terms. Keep audio and clinical/person-level data out of Git. Inspect the actual files and metadata columns:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m tb_cough.inspect_coughvid --metadata "data\metadata.csv" --audio-dir "data\audio"
```

The JSON report is written to `outputs/reports/coughvid_inspection.json`. It records available columns, missing values, audio extensions, duration and sample-rate summaries, and decode-probe failures. It does not treat any COUGHVID field as a TB target.

## 3. Prepare a labeled manifest

Copy `data/manifest_template.csv` to `data/manifest.csv` and add real rows with these columns:

```csv
audio_path,label,subject_id,split
data/audio/example-a.ogg,REAL_DATASET_LABEL,participant-001,train
```

Replace the example with real rows and labels documented for your selected dataset; do not use the placeholder as a real label. `subject_id` enables participant-level splitting. For a dataset with official partitions, include `split` values `train`, `val`, and `test` exactly as assigned. CODA must retain its official participant partitions and follow its validation/evaluation restrictions. Do not put restricted CODA files in this public repository.

COUGHVID has no TB labels. Only use a genuine COUGHVID-supported target for supervised experiments; if none is suitable, use it for pipeline development without training a disease classifier.

## 4. Train

From the repository root, with the virtual environment active:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m tb_cough.train --manifest data/manifest.csv --model capsnet --epochs 40 --batch-size 16
```

For binary experiments, add `--positive-label <exact-label-from-your-CSV>` so sensitivity, specificity, and ROC-AUC use the correct positive class. These metrics are omitted when the positive class has not been explicitly identified.

Choices: `capsnet`, `cnn`, `vgg16`, `resnet50`. Lower `--batch-size` if GPU memory is limited. The trainer reports the selected device and allocated CUDA memory; it saves the best validation checkpoint, the latest resumable checkpoint, training history, and held-out test metrics when a permitted test partition is supplied. Splits are grouped by `subject_id` when present; otherwise a seeded row-level split is used. For CODA, pass `--official-splits`; train and validation are required, and an official test partition is optional. If none is supplied, no test metrics are generated.

Outputs are local and gitignored:

- `models/checkpoints/best_model.pth`
- `models/checkpoints/last_checkpoint.pth`
- `models/final/model_weights.pth`
- `models/final/model_config.json`
- `models/final/preprocessing_config.json`
- `outputs/reports/test.json` and confusion/ROC plots

To resume after interruption, use the saved optimizer checkpoint:

```powershell
python -m tb_cough.train --manifest data/manifest.csv --model capsnet --epochs 40 --resume models/checkpoints/last_checkpoint.pth
```

The `--epochs` value is the final epoch number. Existing outputs are protected; use `--overwrite` only when you intentionally want to replace them.

## 5. Inference

After a valid training run:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -c "from tb_cough.inference import predict_audio; print(predict_audio('path/to/cough.ogg'))"
```

Output probabilities use the label names in the training manifest. A COUGHVID-trained experiment must not be described as TB detection. The model input is a mono 16 kHz log-mel spectrogram resized to `[1, 128, 256]`.

## Included modules

- `src/tb_cough/audio.py`: decoding, resampling, conservative trim/pad, optional Wiener filter, log-mel spectrogram.
- `src/tb_cough/features.py`: optional HOG, train-fitted StandardScaler, and PCA (up to 20 components).
- `src/tb_cough/models.py`: compact CNN, VGG16, ResNet50, and dynamic-routing CapsNet classifier.
- `src/tb_cough/train.py`: CUDA/CPU selection, dataloaders, early stopping, scheduler, checkpoints, test metrics.
- `src/tb_cough/inspect_coughvid.py`: metadata and audio inventory report.
- `src/tb_cough/inference.py`: standalone file prediction using the saved model and preprocessing config.

This is research software, not a diagnosis tool. No training/evaluation numbers are included until produced from authorized data by an actual run.
