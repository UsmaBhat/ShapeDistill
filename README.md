# shapeDistill.py - ShapeDistill: Shape-Constrained Knowledge Distillation for Medical Segmentation

## Overview
`shapeDistill.py` implements a complete pipeline for training U-Net segmentation models with VAE-based shape priors and knowledge distillation. The script trains three models sequentially:
1. **VAE** - Learns shape priors from ground truth masks
2. **Teacher U-Net** - Trained with VAE shape guidance
3. **Student U-Net** - Distilled from teacher using knowledge distillation

## Key Features
- VAE-based shape prior learning with FiLM and spatial attention
- Joint U-Net + VAE training for teacher model
- Knowledge distillation from teacher to student
- Support for 7 medical imaging datasets
- Automatic model checkpointing and loss curve visualization


## Architecture

![ShapeDistill Model Architecture](model.png)

## Requirements
```bash
pip install tensorflow segmentation-models pandas numpy matplotlib opencv-python scikit-learn torch albumentations pyefd pillow
```

## Supported Datasets
- `busi` - Breast Ultrasound Images
- `lggmri` - Low-Grade Glioma MRI
- `kvasir` - Gastrointestinal Polyp
- `ham` - HAM10000 Skin Lesion
- `mpeg` - MPEG7 Shape Dataset
- `left_atrial` - Left Atrial Segmentation
- `ultrasound_nerve` - Ultrasound Nerve Segmentation

## Command Line Arguments
| Argument | Type | Description |
|----------|------|-------------|
| `-alpha` | float | KD loss weight (0-1) |
| `-beta` | float | Auxiliary loss weight (0-1) |
| `-teacher_model` | str | Teacher encoder backbone (e.g., resnet50, resnet34) |
| `-student_model` | str | Student encoder backbone (e.g., resnet18) |
| `-gpu` | str | GPU device ID |
| `-epochs` | int | Number of training epochs |
| `-n` | int | Seed index (0-3) → [0, 101, 200, 40] |
| `-s_run` | int | Train student (1=train, 0=load, -1=eval) |
| `-t_run` | int | Train teacher (1=train, 0=load) |
| `-rerun` | int | Retrain flag (0/1) |
| `-dataset` | str | Dataset name (see supported datasets) |
| `-order` | int | Fourier descriptor order (default: 60) |
| `-run_vae` | int | Train VAE (1=train, 0=load) |

## Usage Examples

### Train Complete Pipeline (VAE + Teacher + Student)
```bash
python shapeDistill.py \
  -alpha 0.7 -beta 0.2 \
  -teacher_model resnet50 -student_model resnet18 \
  -gpu 0 -epochs 200 -n 1 \
  -s_run 1 -t_run 1 -rerun 0 \
  -dataset kvasir -order 60 -run_vae 1
```

### Load Pre-trained VAE and Teacher, Train Only Student
```bash
python shapeDistill.py \
  -alpha 0.7 -beta 0.2 \
  -teacher_model resnet50 -student_model resnet18 \
  -gpu 0 -epochs 200 -n 0 \
  -s_run 1 -t_run 0 -rerun 0 \
  -dataset busi -order 60 -run_vae 0
```

### Evaluation Mode (Load All Models)
```bash
python shapeDistill.py \
  -alpha 0.7 -beta 0.2 \
  -teacher_model resnet50 -student_model resnet18 \
  -gpu 0 -epochs 200 -n 2 \
  -s_run 0 -t_run 0 -rerun 0 \
  -dataset lggmri -order 60 -run_vae 0
```

## Output Structure
```
unet_saved_models/{dataset}_saved_model/{teacher}_{student}/{alpha}_{beta}_{seed}/
├── teacher/
│   ├── best_vae_unet.hdf5
│   ├── teacher.jpg (loss curves)
│   └── fd_results/teacher/ (predictions)
│
KD_unet_saved_models/{dataset}_saved_model/{teacher}_{student}/{alpha}_{beta}_{seed}/
└── student1/
    ├── student1@:{epoch} (checkpoint)
    ├── student.jpg (loss curves)
    └── classification_loss_curves_full_dataset.jpg

shape_saved_models/{dataset}_saved_model/
└── resnet34_vae_mask_model.h5
```

## Model Architecture

### VAE Components
- **Encoder**: ResNet34-based U-Net encoder → latent vector (dim=256)
- **Decoder**: FiLM modulation + spatial attention from latent code
- **Loss**: BCE + SSIM + KL divergence

### Teacher Model (Distiller)
- U-Net with VAE shape guidance
- Loss: Dice + 0.1 × Shape Loss (KL divergence on reconstructions)

### Student Model (KDDistiller)
- Lightweight U-Net distilled from teacher
- Loss: Dice + 0.2 × KD Loss (teacher predictions)

## Training Details
- **Image Size**: 256×256
- **Batch Size**: 8
- **Optimizer**: Adam (lr=1e-4)
- **Augmentation**: Horizontal flip, transpose, shift-scale-rotate
- **Early Stopping**: Patience=40 epochs (VAE), custom for student
- **Metrics**: IoU, F1-score, Dice loss

## Dataset Configuration
Update CSV paths in the script for your dataset:
```python
# Example for BUSI dataset
data_dir='/path/to/Dataset_BUSI_with_GT/'
train_df = pd.read_csv(data_dir+'train.csv')
val_df = pd.read_csv(data_dir+'valid.csv')
test_df = pd.read_csv(data_dir+'test.csv')
```

Expected CSV columns: `image_path`, `mask_path` (and `label` for classification datasets)

## Key Functions

### Data Loading
- `BrainMriDataset`: Custom dataset with augmentation support
- `Dataloader`: Keras Sequence for batch generation
- `load_ben_color()`: Image preprocessing

### Model Classes
- `Distiller`: Teacher model with VAE shape guidance
- `KDDistiller`: Student model with knowledge distillation
- `Sampling`: VAE reparameterization layer

### Callbacks
- `SaveBestUNetCallback`: Saves teacher model at best IoU
- `CustomEarlyStopping`: Saves student model with custom logic

### Utilities
- `save_plot()`: Generates loss/metric curves
- `get_best_model()`: Retrieves best checkpoint
- `save_test_outputs()`: Saves predictions and contours

## Training Time
The script reports training time for each component:
- VAE training time
- Teacher training time
- Student training time

## Evaluation
Final evaluation on test set:
```python
distiller.evaluate(test_dataloader)   # Teacher
KDdistiller.evaluate(test_dataloader) # Student
```

Metrics: IoU, F1-score, Dice loss

## Notes
- VAE uses ResNet34 backbone (hardcoded)
- Teacher/student backbones are configurable via CLI
- Shape loss weight is fixed at 0.1 for teacher, 0.2 for student
- Script exits after training; remove `exit()` to run final test predictions
- Uncomment final section to save student predictions on test set

## Troubleshooting
- **CSV not found**: Update dataset paths in the dataset configuration blocks
- **GPU memory**: Reduce batch size or image size
- **Encoder not found**: Verify backbone name with `segmentation-models` library
- **Checkpoint errors**: Ensure output directories exist and have write permissions

## Related Scripts

### old_btcv_vae.py - BTCV Multi-Organ Segmentation

**Purpose**: VAE-guided U-Net training for BTCV (Beyond the Cranial Vault) multi-organ CT segmentation.

**Key Differences from shapeDistill.py**:
- **Dataset**: BTCV CT scans with 14 organ classes (liver, kidneys, spleen, pancreas, aorta, etc.)
- **Input Format**: Pre-saved numpy arrays instead of CSV files
- **Multi-class**: 14-class segmentation vs binary segmentation
- **Data Loading**: Direct numpy array loading (train_images.npy, train_masks.npy)
- **Loss Function**: Categorical focal dice loss for class imbalance
- **Activation**: Softmax (multi-class) vs sigmoid (binary)

**Usage**:
```bash
python old_btcv_vae.py \
  -alpha 0.7 -beta 0.2 \
  -teacher_model resnet50 -student_model mobilenet \
  -gpu 0 -epochs 200 -n 1 \
  -s_run 0 -t_run 1 -rerun 0 \
  -dataset btcv -order 60 -run_vae 1
```

**Data Requirements**:
- `/path/to/btcv-data/data/kaggle_btcv/train_images.npy`
- `/path/to/btcv-data/data/kaggle_btcv/train_masks.npy`
- `/path/to/btcv-data/data/kaggle_btcv/val_images.npy`
- `/path/to/btcv-data/data/kaggle_btcv/val_masks.npy`
- `/path/to/btcv-data/data/kaggle_btcv/test_images.npy`
- `/path/to/btcv-data/data/kaggle_btcv/test_masks.npy`

**Output Structure**:
```
old_VAE/{dataset}_saved_model/{teacher}_{teacher}/{alpha}_{beta}_{seed}/
unet_saved_models/{dataset}_saved_model/{teacher}_{teacher}/{alpha}_{beta}_{seed}/teacher/
  ├── best_vae_unet.hdf5
  ├── teacher.jpg
  └── results/ (colored masks with 14-class visualization)
```

**Organ Classes** (NUM_CLASSES=14):
0. Background, 1. Liver, 2. Right Kidney, 3. Left Kidney, 4. Spleen, 5. Pancreas, 6. Aorta, 7. IVC, 8. Portal Vein, 9. Stomach, 10. Gallbladder, 11. Esophagus, 12. Right Adrenal Gland, 13. Left Adrenal Gland

---

### chaos_vae.py - CHAOS Abdominal MRI Segmentation

**Purpose**: VAE-guided U-Net training for CHAOS (Combined Healthy Abdominal Organ Segmentation) MRI dataset.

**Key Differences from shapeDistill.py**:
- **Dataset**: CHAOS MRI scans with 5 organ classes (background, liver, right kidney, left kidney, spleen)
- **Input Format**: CSV with DICOM image paths and PNG mask paths
- **Data Split Strategy**: Patient-based splitting (no data leakage between patients)
- **DICOM Support**: Reads DICOM files using pydicom library
- **Modality**: MRI (T1-DUAL, T2-SPIR) vs general medical images
- **Smart Splitting**: Automatically places patient with most images in training set

**Usage**:
```bash
python chaos_vae.py \
  -alpha 0.7 -beta 0.2 \
  -teacher_model resnet50 -student_model mobilenet \
  -gpu 0 -epochs 200 -n 0 \
  -s_run 0 -t_run 1 -rerun 0 \
  -dataset chaos -order 60 -run_vae 1
```

**Data Requirements**:
- CSV file: `/path/to/chaos-combined-ct-mr-healthy-abdominal-organ/mr_image_ground_truth_mapping.csv`
- CSV columns: `image_path`, `ground_truth_path`, `patient_id`, `dataset_type`, `modality`
- DICOM images (.dcm) and PNG masks

**Patient-Based Splitting**:
1. Identifies patient with maximum images → automatically placed in training set
2. Remaining patients split: 75% train / 15% val / 10% test
3. No patient overlap between splits (prevents data leakage)
4. Split info saved to JSON for reproducibility

**Mask Value Mapping**:
- Input mask values: 0, 63, 127, 191, 255 (grayscale palette)
- Mapped to classes: 0 (bg), 1 (liver), 2 (R-kidney), 3 (L-kidney), 4 (spleen)

**Output Structure**:
```
baseline/{dataset}_saved_model/{teacher}_{teacher}/{alpha}_{beta}_{seed}/baseline/
  ├── results/ (predictions with reverted mask values)
  └── data_split_seed_{seed}.json (split information)

unet_saved_models/{dataset}_saved_model/{teacher}_{teacher}/{alpha}_{beta}_{seed}/teacher/
  ├── best_vae_unet.hdf5
  ├── teacher.jpg
  └── fd_results/teacher/ (VAE-guided predictions)
```

**Organ Classes** (NUM_CLASSES=5):
0. Background, 1. Liver, 2. Right Kidney, 3. Left Kidney, 4. Spleen

**Additional Requirements**:
```bash
pip install pydicom  # For DICOM file reading
```

---

## Comparison Table

| Feature | shapeDistill.py | old_btcv_vae.py | chaos_vae.py |
|---------|---------|-----------------|---------------|
| **Task** | Binary segmentation | 14-class organ segmentation | 5-class organ segmentation |
| **Datasets** | 7 medical datasets | BTCV CT | CHAOS MRI |
| **Input Format** | CSV with image paths | Numpy arrays | CSV with DICOM paths |
| **Classes** | 1 (binary) | 14 organs | 5 organs |
| **Activation** | Sigmoid | Softmax | Softmax |
| **Loss** | Dice + Shape | Categorical Focal Dice | Dice + Shape |
| **Image Format** | PNG/JPG | Numpy | DICOM |
| **Data Split** | Random/stratified | Pre-split arrays | Patient-based |
| **KD Support** | Yes (Teacher→Student) | Teacher only | Teacher only |
| **Latent Dim** | 256 | 512 | 512 |

---

## Citation
If you use this code, please cite the repository and relevant papers on U-Net, VAE, and knowledge distillation.
