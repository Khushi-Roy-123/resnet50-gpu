# Dataset and Checkpoint Provisioning

## Status legend

- **Verified:** confirmed from repository code or the current workspace.
- **Needs confirmation:** not recorded by repository files and must be confirmed by the dataset owner/provider before publication or redistribution.

## Dataset identity

### Verified

- README identifies the dataset as **Intel Image Classification**.
- It is an ImageFolder-style scene image dataset with six classes:
  - `buildings`
  - `forest`
  - `glacier`
  - `mountain`
  - `sea`
  - `street`
- The repository uses `seg_train/seg_train` for training and validation and `seg_test/seg_test` for testing.
- The training folder contains 14,034 images.
- The test folder contains 3,000 images.
- Class counts in the current workspace are:

| Class | Training-folder images | Test-folder images |
|---|---:|---:|
| buildings | 2,191 | 437 |
| forest | 2,271 | 474 |
| glacier | 2,404 | 553 |
| mountain | 2,512 | 525 |
| sea | 2,274 | 510 |
| street | 2,382 | 501 |

- `src/data.py` uses a deterministic 42-seed permutation of the training-folder indices and assigns 80% to training and 20% to validation.
- Training uses random horizontal flip, resize to `224 x 224`, `ToTensor`, and normalization with mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
- Validation and test use the same resize/ToTensor/normalization transform but no horizontal flip.
- `seg_pred/seg_pred` is present but is not used by `src/data.py`.

### Needs confirmation

- The exact upstream provider/archive name and canonical download URL are not recorded in repository files.
- The redistribution terms and license for the images and archive are not recorded.
- The archive's original checksums are not recorded.
- The provenance of the current extracted folders should be confirmed before public release.

Do not publish dataset redistribution instructions or claim a license until the archive provider's terms and the applicable image licenses have been verified. No URL or license is invented in this document.

## Expected directory structure

Run commands from the repository root:

```text
ResNet-50/
├── data/
│   ├── seg_train/
│   │   └── seg_train/
│   │       ├── buildings/
│   │       ├── forest/
│   │       ├── glacier/
│   │       ├── mountain/
│   │       ├── sea/
│   │       └── street/
│   ├── seg_test/
│   │   └── seg_test/
│   │       ├── buildings/
│   │       ├── forest/
│   │       ├── glacier/
│   │       ├── mountain/
│   │       ├── sea/
│   │       └── street/
│   └── seg_pred/
│       └── seg_pred/
└── results/
    └── best_model.pth
```

The double `seg_train/seg_train` and `seg_test/seg_test` nesting is intentional and is required by `src/data.py`.

## Dataset download and extraction

The repository does not currently contain a verified download script or canonical URL. The documented process is:

1. Obtain the matching archive from a provider whose redistribution terms you have confirmed.
2. Place the archive in a temporary location outside the repository if it is large.
3. Inspect the archive before extraction and avoid overwriting repository files.
4. Extract the archive into a staging directory.
5. Normalize the extracted directories until they match the exact structure above.
6. Run `python check_data.py` to confirm loader-visible counts.

Example placeholder commands show only extraction mechanics; replace `<ARCHIVE>` and `<STAGING>` with paths you choose:

```bash
mkdir -p <STAGING>
unzip <ARCHIVE>.zip -d <STAGING>
```

For a tar archive:

```bash
mkdir -p <STAGING>
tar -xf <ARCHIVE>.tar -C <STAGING>
```

The archive's actual top-level folders may differ, so verify and normalize the final layout manually. Do not infer or publish a download URL or license without confirmation from the archive owner/provider.

After provisioning, verify the loader contract:

```bash
python check_data.py
```

A valid setup should report:

- Training images: 14,034
- Validation images: 11,227
- Test images: 3,000

The validation count follows `floor(20% of 14,034)`: 2,807, while 11,227 are in the training subset.

## Trained checkpoint

### Verified

- Checkpoint path: `results/best_model.pth`
- File size: 91 MiB (approximately 94,400,465 bytes)
- SHA-256: `406d8212c94e6a2ff3c88a0d278dcac4669270134ed8c79570f5f76c27a5954f`
- The file is a PyTorch state dictionary wrapper containing:
  - `model_state_dict`
  - `classes`
  - `val_accuracy`
- It is loaded with `weights_only=False` because the dictionary is not a raw tensor-only checkpoint.
- The repository ignores `results/*.pth`; it is not currently tracked by Git.

Do not move or upload the checkpoint as part of this documentation task.

## Reproducing the checkpoint

The repository's existing training script performs two stages:

1. Classification-head stage:
   - Epochs: 3
   - Learning rate: `1e-3`
   - Frozen backbone except `model.fc`
   - AdamW weight decay: `1e-4`
2. Fine-tune stage:
   - Epochs: 5
   - Learning rate: `1e-4`
   - `model.layer4` and `model.fc` trainable

Shared settings:

- Architecture: torchvision ResNet-50
- Batch size: 16
- FP16 AMP on CUDA
- Loss: cross entropy
- Optimizer: AdamW
- Validation split: fixed seed 42, 80/20 split of `seg_train/seg_train`
- Training save location: `results/best_model.pth`
- Base pretrained weights: torchvision `ResNet50_Weights.DEFAULT`

Before retraining:

```bash
python check_data.py
python check_gpu.py
```

Run training from the repository root:

```bash
python -m src.training.train
```

Evaluate the resulting test checkpoint:

```bash
python -m src.training.evaluate
```

Reproducing the exact checkpoint additionally depends on confirming the pretrained-weight source/cache, dataset extraction, random/seeding behavior, GPU kernels, cuDNN behavior and nondeterministic operations. The script currently does not pin a global seed or deterministic cuDNN mode.

## Missing-file behavior

- Missing `data/seg_train/seg_train` or `data/seg_test/seg_test` should raise a clear `FileNotFoundError` before `ImageFolder` is constructed.
- Missing class folders or a class mismatch should be reported as invalid dataset structure.
- Missing `results/best_model.pth` should raise a clear `FileNotFoundError` that instructs the user to train or download a separately documented checkpoint.

The repository should not infer that a missing checkpoint is safe to create by starting training accidentally.

## Releasing dataset/checkpoint artifacts

- Do not commit dataset images or extracted archives unless redistribution is explicitly permitted.
- Do not commit the trained checkpoint by default until license, provenance and file-hosting policy are confirmed.
- If a checkpoint is provided separately, document a verified URL or mirror, SHA-256, creation environment and file size.
- If it is regenerated locally, document the exact command and resulting environment separately from benchmark timing artifacts.
