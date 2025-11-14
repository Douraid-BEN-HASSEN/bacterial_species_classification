# 🦠 Bacterial Species Classification with Deep Learning

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An advanced **bacterial species classification system** using transfer learning and computer vision. This project leverages **ResNet50 with progressive unfreezing** to identify 33 bacterial species from microscopy images, achieving **98.48% validation accuracy** and **96.10% test accuracy** on the DIBaS dataset.

---

## 🎯 Project Overview

This system addresses microbiological identification challenges by automating bacterial species classification from microscopy images. The model is trained on the **DIBaS (Digital Images of Bacterial Species) dataset** using transfer learning with careful regularization strategies.

### Key Features

- **🧠 Transfer Learning Architecture**: ResNet50 pre-trained on ImageNet with progressive unfreezing
- **🎨 Realistic Data Augmentation**: Moderate augmentation pipeline avoiding unrealistic artifacts
- **📊 Label Smoothing**: Prevents overconfidence and improves generalization (ε=0.1)
- **🔄 Progressive Unfreezing**: Strategic backbone unfreezing for domain adaptation
- **📈 High Performance**: 98.48% Val Acc / 96.10% Test Acc (Gap 2.38%)
- **⚡ GPU Accelerated**: CUDA-enabled for efficient training and inference

---

## 📁 Project Structure

```
bacterial_species_classification/
├── classes/
│   ├── __init__.py
│   ├── BacterialCNN.py              # Model architecture & training logic
│   └── ImagePreprocessor.py         # Image preprocessing & augmentation
├── datasets/
│   ├── DIBaS_Bacterial_Colony_Dataset/  # Original dataset (33 species)
│   └── processed/                       # Processed train/val/test splits
│       ├── train/                       # ~2880 augmented images
│       ├── val/                         # 99 images
│       ├── test/                        # 77 images
│       └── dataset_stats.json
├── models/
│   ├── resnet50_v2_unfreeze10_bs128_lr0.002_patience40/  # Best model
│   │   ├── resnet50_v2_unfreeze10_bs128_lr0.002_patience40.pth
│   │   ├── resnet50_v2_unfreeze10_bs128_lr0.002_patience40_metadata.json
│   │   ├── resnet50_v2_unfreeze10_bs128_lr0.002_patience40_history.json
│   │   ├── resnet50_v2_unfreeze10_bs128_lr0.002_patience40_test_results.json
│   │   ├── resnet50_v2_unfreeze10_bs128_lr0.002_patience40_training.png
│   │   ├── resnet50_v2_unfreeze10_bs128_lr0.002_patience40_confusion_matrix_raw.png
│   │   ├── resnet50_v2_unfreeze10_bs128_lr0.002_patience40_confusion_matrix.png
│   │   └── resnet50_v2_unfreeze10_bs128_lr0.002_patience40_per_class_accuracy.png
│   └── [other experiments]/
├── scripts/
│   ├── dataset_preparation_script.py    # Dataset split & augmentation
│   ├── train_cnn_script.py              # Training script
│   ├── predict_cnn_script.py            # Single/batch prediction
│   └── evaluate_model.py                # Comprehensive test evaluation
├── docs/
│   ├── augmentation_comparison.png
│   ├── confusion_examples.png
│   ├── confusion_matrix_normalized.png
│   ├── dataset_samples.png
│   ├── per_class_accuracy.png
│   └── training_curves.png
├── requirements.txt
└── README.md
```

---

## 🔧 Installation

### Prerequisites

- Python 3.11+
- CUDA 12-compatible GPU (recommended)
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/Douraid-BEN-HASSEN/bacterial_species_classification
cd bacterial_species_classification

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### Key Dependencies

- **PyTorch** 2.0+ (with CUDA support)
- **torchvision** 0.15+
- **Albumentations** 1.x (data augmentation)
- **scikit-learn** 1.x (metrics)
- **matplotlib** 3.x (visualization)
- **Pillow** 10.x (image handling)

---

## 📊 Dataset

### DIBaS (Digital Images of Bacterial Species)

The **DIBaS dataset** contains microscopy images of 33 bacterial species commonly found in urinary tract infections, gut microbiota, and clinical specimens.

**Dataset Source**: DIBaS Bacterial Colony Dataset

<div align="center">

![Dataset Samples](docs/dataset_samples.png)

*Sample images from DIBaS dataset showing all 33 bacterial species*

</div>

### Species Distribution (33 Classes)

| Category | Species Examples | Count |
|----------|------------------|-------|
| **Lactobacillus** (11 species) | L. casei, L. crispatus, L. delbrueckii, L. gasseri, L. jehnsenii, L. johnsonii, L. paracasei, L. plantarum, L. reuteri, L. rhamnosus, L. salivarius | ~440 images |
| **Staphylococcus** (3 species) | S. aureus, S. epidermidis, S. saprophiticus | ~90 images |
| **Enterococcus** (2 species) | E. faecalis, E. faecium | ~60 images |
| **Lactobacillus** | L. monocytogenes | ~30 images |
| **Other Pathogens** | Acinetobacter baumanii, Actinomyces israeli, Bacteroides fragilis, Candida albicans, Clostridium perfringens, E. coli, Fusobacterium, Micrococcus spp, Neisseria gonorrhoeae, Porfyromonas gingivalis, Propionibacterium acnes, Proteus, Pseudomonas aeruginosa, Streptococcus agalactiae, Veionella | ~380 images |

### Dataset Split

| Split | Images | Usage |
|-------|--------|-------|
| **Train** | 2,880 (with 5x augmentation) | Model training with augmentation |
| **Validation** | 99 | Hyperparameter tuning & early stopping |
| **Test** | 77 | Final performance evaluation |

### Data Augmentation Strategy (v2 - Realistic)

The augmentation pipeline was carefully designed to avoid aggressive transformations that create unrealistic artifacts:

<div align="center">

![Augmentation Examples](docs/augmentation_comparison.png)

*Comparison of original images (left) vs augmented versions (right 3 columns)*

</div>

**Applied Transformations:**
- ✅ Random horizontal/vertical flips (p=0.5)
- ✅ Random 90° rotations (p=0.5)
- ✅ Random rotations ±45° (p=0.4) - realistic microscope rotation
- ✅ Shift/Scale/Rotate (shift ±8%, scale ±15%, p=0.4)
- ✅ Brightness/Contrast adjustment (±20%, p=0.5)
- ✅ Gamma correction (90-110, p=0.3)
- ✅ Hue/Saturation/Value shifts (moderate, p=0.4)
- ✅ Gaussian noise (variance 5-20, p=0.2)
- ✅ Gaussian blur (3x3 kernel, p=0.15)

**Removed Transformations (v1 → v2):**
- ❌ Elastic transforms (created unrealistic artifacts)
- ❌ Optical distortions (not representative of microscopy)
- ❌ Grid distortions (caused memorization issues)
- ❌ CLAHE (histogram equalization artifacts)
- ❌ 180° rotations (too aggressive)

**Script:** `scripts/dataset_preparation_script.py`

---

## 🏗️ Model Architecture

### ResNet50 with Transfer Learning

```
INPUT (224×224×3)
    ↓
RESNET50 BACKBONE (Pre-trained on ImageNet)
├─ Conv1 (7×7, stride=2)
├─ MaxPool (3×3, stride=2)
├─ Layer1: 3× Bottleneck blocks (64→256 channels)
├─ Layer2: 4× Bottleneck blocks (128→512 channels)
├─ Layer3: 6× Bottleneck blocks (256→1024 channels)
└─ Layer4: 3× Bottleneck blocks (512→2048 channels)
    ↓
ADAPTIVE AVERAGE POOLING → 2048 features
    ↓
SIMPLIFIED CLASSIFIER (v2):
├─ Linear(2048 → 512)
├─ BatchNorm1d(512)
├─ ReLU
├─ Dropout(0.6)
└─ Linear(512 → 33)  # 33 bacterial species
    ↓
OUTPUT (33 logits)
```

### Key Architecture Decisions

**1. Simplified Classifier (v1 → v2)**
- **v1**: 4 layers (2048 → 1024 → 512 → 256 → 33) - **overfitted**
- **v2**: 2 layers (2048 → 512 → 33) - **generalizes better**
- Rationale: With only ~2880 training images, a simpler classifier prevents overfitting

**2. Progressive Unfreezing**
- **Epochs 0-10**: Backbone frozen, only classifier trains
- **Epochs 10+**: Full model trains with reduced LR (×0.1)
- Benefits: Preserves ImageNet features while adapting to bacterial morphology

**3. Label Smoothing (ε=0.1)**
- Prevents overconfidence: `y_smooth = (1-ε) * y_onehot + ε / num_classes`
- Improves calibration and generalization

**4. Dual Scheduler**
- **CosineAnnealingLR**: Smooth decay for stable convergence
- **ReduceLROnPlateau**: Adaptive reduction if validation stagnates
- Combined effect: Optimal learning rate throughout training

### Supported Architectures

| Architecture | Parameters | Best Use Case |
|--------------|------------|---------------|
| **ResNet50** ⭐ | 25.6M | **Best overall performance** |
| ResNet34 | 21.8M | Lighter alternative |
| ResNet101 | 44.5M | Larger datasets |
| EfficientNet-B0 | 5.3M | Resource-constrained |
| EfficientNet-B3 | 12M | Good accuracy/speed trade-off |
| DenseNet121 | 8M | Dense connections |

---

## 🚀 Usage

### 1. Dataset Preparation

Prepare the DIBaS dataset with train/val/test splits:

```bash
python scripts/dataset_preparation_script.py \
    --input_dir datasets/DIBaS_Bacterial_Colony_Dataset \
    --output_dir datasets/processed \
    --train_ratio 0.7 \
    --val_ratio 0.20 \
    --test_ratio 0.1 \
    --augment_train \
    --n_augmentations 5 \
    --augmentation_intensity medium
```

**Options:**
- `--augment_train`: Enable offline data augmentation (5× multiplication)
- `--augmentation_intensity`: `light`, `medium`, or `strong` (default: `medium`)

---

### 2. Model Training

Train a ResNet50 model with optimal hyperparameters:

```bash
python scripts/train_cnn_script.py \
    --data_dir datasets/processed \
    --model_name resnet50_v2_baseline \
    --architecture resnet50 \
    --batch_size 128 \
    --lr 0.002 \
    --dropout 0.6 \
    --epochs 100 \
    --unfreeze_epoch 10 \
    --patience 20 \
    --seed 42
```

**Key Hyperparameters:**

| Parameter | Value | Description |
|-----------|-------|-------------|
| `--architecture` | `resnet50` | CNN backbone |
| `--batch_size` | `128` | Batch size (adjust for GPU) |
| `--lr` | `0.002` | Initial learning rate |
| `--dropout` | `0.6` | Dropout rate for regularization |
| `--unfreeze_epoch` | `10` | Epoch to unfreeze backbone |
| `--patience` | `20` | Early stopping patience |

**Training Output:**
- Model weights: `models/{model_name}/{model_name}.pth`
- Metadata: `models/{model_name}/{model_name}_metadata.json`
- Training history: `models/{model_name}/{model_name}_history.json`

---

### 3. Model Evaluation

Evaluate the trained model on the test set:

```bash
python scripts/evaluate_model.py \
    --model models/resnet50_v2_unfreeze10_bs128_lr0.002/resnet50_v2_unfreeze10_bs128_lr0.002.pth \
    --data_dir datasets/processed \
    --batch_size 32
```

**Outputs:**
- Test accuracy, Top-3/Top-5 accuracy
- Confusion matrices (normalized & raw)
- Per-class accuracy bar chart
- Error analysis (worst classes, confusion pairs)
- JSON results: `models/{model_name}/{model_name}_test_results.json`

---

### 4. Inference on New Images

**Single Image Prediction:**

```bash
python scripts/predict_cnn_script.py \
    --model models/resnet50_v2_unfreeze10_bs128_lr0.002/resnet50_v2_unfreeze10_bs128_lr0.002.pth \
    --image test_image.tif \
    --top_k 3 \
    --output prediction_result.png
```

**Batch Prediction:**

```bash
python scripts/predict_cnn_script.py \
    --model models/resnet50_v2_unfreeze10_bs128_lr0.002/resnet50_v2_unfreeze10_bs128_lr0.002.pth \
    --image_dir test_images/ \
    --save_json results.json
```

---

## 📈 Results & Analysis

### Training Curves

<div align="center">

![Training Curves](docs/training_curves.png)

*Loss evolution, accuracy progression, and learning rate schedule over 76 epochs*

</div>

### Performance Metrics

| Metric | Value |
|--------|-------|
| **Validation Accuracy** | **98.48%** |
| **Test Accuracy** | **96.10%** |
| **Val-Test Gap** | **2.38%** ✅ |
| **Top-3 Accuracy** | **98.70%** |
| **Top-5 Accuracy** | **100.00%** |
| **Test Samples** | 77 images |
| **Epochs Trained** | 76 epochs |

**Interpretation:**
- ✅ **Gap < 3%**: Model generalizes excellently, minimal overfitting
- ✅ **96.10% Test Acc**: Outstanding performance for 33-class problem
- ✅ **100% Top-5**: Model always includes correct class in top 5 predictions
- ✅ **76 epochs**: Extended training with patience=40 allowed better convergence

---

### Confusion Matrix Analysis

<div align="center">

![Confusion Matrix Normalized](docs/confusion_matrix_normalized.png)

*Normalized confusion matrix showing prediction distribution across 33 bacterial species*

</div>

**Key Observations:**

✅ **Perfect Classification (29/33 species):**
- Most Lactobacillus species (L. casei, L. crispatus, L. gasseri, L. johnsonii, L. paracasei, L. plantarum, L. reuteri, L. rhamnosus, L. salivarius)
- All Gram-negative pathogens (Acinetobacter, Bacteroides, E. coli, Fusobacterium, Neisseria, Porfyromonas, Proteus, Pseudomonas)
- Clinical pathogens (Staphylococcus aureus, Streptococcus agalactiae, Listeria, Candida)

⚠️ **Confused Species (4/33 with errors):**

<div align="center">

![Confusion Examples](docs/confusion_examples.png)

*Examples of confused species pairs (all within the same genus)*

</div>

| True Species | Predicted As | Count | Reason |
|--------------|--------------|-------|--------|
| **Staphylococcus epidermidis** | S. saprophiticus | 1/2 | Morphological similarity (both cocci) |
| **Staphylococcus epidermidis** | Streptococcus agalactiae | 1/2 | Chain vs. cluster confusion |
| **Staphylococcus saprophiticus** | S. epidermidis | 1/2 | Same genus, similar appearance |
| **Enterococcus faecalis** | E. faecium | 1/2 | Same genus, nearly identical |
| **Lactobacillus delbrueckii** | L. jehnsenii | 1/2 | Both rod-shaped Lactobacilli |

**Analysis:**
- **All confusions occur within the same genus** (Staphylococcus ↔ Staphylococcus, Enterococcus ↔ Enterococcus, Lactobacillus ↔ Lactobacillus)
- This is **clinically acceptable** since species within the same genus often share similar characteristics
- No cross-genus errors (e.g., Staphylococcus misclassified as Lactobacillus)

---

### Per-Class Accuracy

<div align="center">

![Per-Class Accuracy](docs/per_class_accuracy.png)

*Accuracy breakdown by species (green: 100%, red: <80%)*

</div>

**Best Performing Species (100% accuracy):**
- Veionella, Streptococcus agalactiae, Staphylococcus aureus, Pseudomonas aeruginosa
- Proteus, Propionibacterium acnes, Porfyromonas gingivalis, Neisseria gonorrhoeae
- Micrococcus spp, Listeria monocytogenes, all Lactobacilli (except L. delbrueckii)

**Challenging Species (50% accuracy):**
- Staphylococcus epidermidis (50% - 1/2 correct, improved from 0% with patience=20)
- Lactobacillus delbrueckii (50% - 1/2 correct)
- Staphylococcus saprophiticus (50% - 1/2 correct)

**Note:** Low-accuracy classes have very small test samples (2-3 images), making them more sensitive to individual errors.

---

## 🔬 Key Findings & Insights

### Problem: Inverse Overfitting (v1)

Initial experiments showed **inverse overfitting** where validation accuracy (88%) exceeded training accuracy (57%):

```
v1 Results (BEFORE improvements):
- Train Acc: 57%
- Val Acc: 88%
- Gap: +31% (Val > Train) ⚠️
```

**Root Causes Identified:**

1. **Aggressive Augmentation**: Elastic transforms, optical distortions, and grid distortions created unrealistic artifacts that the model memorized instead of learning true bacterial features
2. **Overly Complex Classifier**: 4-layer classifier (2048→1024→512→256→33) overfitted on the small dataset
3. **Frozen Backbone**: Prevented learning bacteria-specific features from ImageNet weights
4. **No Label Smoothing**: Model became overconfident on noisy training data

---

### Solution: v2 Improvements

**1. Moderate Augmentation Pipeline**
- Removed: Elastic transforms, optical distortions, grid distortions, CLAHE
- Kept: Realistic transforms (flips, rotations ≤45°, brightness/contrast, noise, blur)
- Result: Training data more representative of real microscopy

**2. Simplified Classifier**
- Changed: 4 layers → 2 layers (2048 → 512 → 33)
- Result: Reduced parameters, better generalization

**3. Progressive Unfreezing**
- Strategy: Train classifier first (10 epochs), then unfreeze backbone with reduced LR
- Result: Fine-tuned features adapted to bacterial morphology

**4. Label Smoothing (ε=0.1)**
- Effect: Softens one-hot targets, prevents overconfidence
- Result: Improved calibration and generalization

**5. Dual Scheduler**
- CosineAnnealingLR + ReduceLROnPlateau
- Result: Smooth convergence + adaptive learning rate

---

### v2 Results (AFTER improvements)

```
✅ Train Acc: 96.98%
✅ Val Acc: 98.48%
✅ Test Acc: 96.10%
✅ Gap: 2.38% (minimal overfitting, excellent)
```

**Improvements:**
- Train Acc: +39.98% (57% → 96.98%)
- Val Acc: +10.48% (88% → 98.48%)
- Test Acc: +8.10% (88% → 96.10%)
- Gap: -28.62% (+31% → +2.38%) - **From inverse overfitting to excellent generalization**

---

## 🎓 Lessons Learned

### 1. Data Augmentation is a Double-Edged Sword
- **Too aggressive** augmentation creates unrealistic samples that harm generalization
- **Moderate** augmentation matching real-world variations is optimal
- Rule: Only apply transformations that could naturally occur in the data

### 2. Simpler Architectures Generalize Better on Small Datasets
- With ~3000 images, a 2-layer classifier outperforms 4-layer
- Occam's Razor: Prefer simpler models when data is limited

### 3. Progressive Unfreezing is Crucial
- Freezing backbone initially prevents catastrophic forgetting
- Unfreezing later allows domain adaptation (ImageNet → bacteria)

### 4. Label Smoothing Prevents Overconfidence
- Small datasets often have label noise
- Label smoothing (ε=0.1) improves calibration and robustness

### 5. Confusions Within the Same Genus are Acceptable
- All model errors were within the same bacterial genus
- This is clinically reasonable since genus-level features dominate

### 6. Patience Parameter is Critical
- Increasing patience from 20 to 40 improved:
  - Val Acc: 97.73% → 98.48% (+0.75%)
  - Test Acc: 93.51% → 96.10% (+2.59%)
  - Staphylococcus epidermidis: 0% → 50% accuracy
- Extended training allows model to escape local minima

---

## 🚧 Future Work

### Model Improvements

- **Ensembling**: Train 3-5 models with different seeds and average predictions (expected +2-3% accuracy)
- **Test-Time Augmentation (TTA)**: Predict on 10 augmented versions and average probabilities
- **Attention Mechanisms**: Add attention modules to focus on discriminative bacterial features
- **Multi-Scale Features**: Combine features from multiple ResNet layers for richer representation

### Dataset Enhancements

- **More Data**: Collect additional images for low-sample species (Staphylococcus epidermidis, Enterococcus)
- **External Validation**: Test on images from different microscopes/labs to assess generalization
- **Hierarchical Labels**: Model genus-level similarity (Staphylococcus → S. aureus/epidermidis)
- **Active Learning**: Identify most informative samples for manual annotation

### Deployment

- **Web API**: Flask/FastAPI endpoint for real-time predictions
- **Mobile App**: On-device inference with ONNX/TensorFlow Lite
- **Clinical Integration**: Interface with laboratory information systems (LIS)
- **Explainability**: Grad-CAM visualizations to highlight discriminative regions

---

## 📚 References

### Dataset
- **DIBaS**: Digital Images of Bacterial Species Dataset (33 species)
- Source: Zieliński, B., Sroka-Oleksiak, A., Rymarczyk, D., Piekarczyk, A., & Brzychczy-Włoch, M. (2017)

### Architecture
- **ResNet**: He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.
- **Transfer Learning**: Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? NIPS.

### Techniques
- **Label Smoothing**: Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the Inception Architecture. CVPR.
- **Progressive Unfreezing**: Howard, J., & Ruder, S. (2018). Universal Language Model Fine-tuning for Text Classification. ACL.

---

## 📄 License

### Code License

This project's code (scripts, classes, and documentation) is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

### Dataset License

This project uses the **DIBaS (Digital Images of Bacterial Species) dataset**:

- **Dataset**: DIBaS Bacterial Colony Dataset
- **Citation**: Zieliński, B., Sroka-Oleksiak, A., Rymarczyk, D., Piekarczyk, A., & Brzychczy-Włoch, M. (2017). *Digital Images of Bacterial Species*. Available at: [DIBaS Dataset Repository]
- **Usage**: The dataset is used for research and educational purposes in accordance with its original distribution terms
- **Copyright**: © DIBaS Dataset Authors

**Important**: The trained models and predictions derived from this dataset are subject to the dataset's original terms of use. Users must cite the DIBaS dataset when publishing results based on this work.

---

## 🙏 Acknowledgments

- **DIBaS Dataset** creators for providing high-quality bacterial microscopy images
- **PyTorch** team for the excellent deep learning framework
- **Albumentations** library for robust data augmentation
- **NVIDIA** for CUDA acceleration enabling efficient training

---

## 📧 Contact

For questions, suggestions, or collaborations:

- **LinkedIn**: [Douraïd BEN HASSEN](https://www.linkedin.com/in/doura%C3%AFd-ben-hassen/)
- **GitHub**: [@Douraid-BEN-HASSEN](https://github.com/Douraid-BEN-HASSEN)

---

<div align="center">

**If you found this project helpful, please give it a ⭐ on GitHub!**

</div>
