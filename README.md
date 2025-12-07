# 🌊 Underwater Image Enhancement — GAN vs. CNN Comparative Study

This repository contains the code, models, and scripts developed for an experimental comparison of underwater image enhancement architectures, including Generative Adversarial Networks (GANs) and CNN-based models.  
The project evaluates performance, stability, and visual quality across different Underwater Image Enhancement (UIE) approaches.

---

## 📘 Overview

The study compares five representative architectures:

| Type | Model | Description |
|------|--------|-------------|
| GAN | FUnIE-GAN | U-Net generator with PatchGAN discriminator for fast underwater enhancement. |
| GAN | Ucolor | Encoder–decoder architecture with enhanced color attention. |
| GAN | PUGAN | Perceptual GAN with progressive refinement and VGG19-based perceptual loss. |
| CNN | U-Trans | Hybrid CNN + Transformer architecture for supervised enhancement. |
| CNN | WaterNet | Self-supervised model combining multiple internal corrections (WB, GC, HE). |

All models were trained on a unified dataset, **MIXED_512**, derived from EUVP and UIEB with paired input/target images resized to **512×512**.

---

## 🧩 Project Structure

```
UnderwaterEnhancement/
│
├── data/
│   ├── processed/
│   │   ├── MIXED_512/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │
│   └── raw/
│
├── models/
│   ├── funie_gan.py
│   ├── ucolor.py
│   ├── pugan.py
│   ├── utrans.py
│   └── waternet.py
│
├── scripts/
│   ├── train_funiegan.py
│   ├── train_ucolor.py
│   ├── train_pugan.py
│   ├── train_utrans.py
│   ├── train_waternet.py
│   ├── eval_paired_metrics.py
│   ├── dataset_loader.py
│   └── dataset_waternet.py
│
├── outputs/
│   ├── funie_gan_mixed_512/
│   ├── ucolor_mixed_512/
│   ├── pugan_mixed_512/
│   ├── utrans_mixed_512/
│   └── waternet_mixed_512/
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup and Installation

### Requirements
- Python 3.10+
- CUDA 12.0+ (optional but recommended)
- PyTorch 2.1+
- Anaconda/Miniconda recommended

### Installation

```bash
conda create -n underwater python=3.10
conda activate underwater
pip install -r requirements.txt
```

Check GPU availability:

```bash
nvidia-smi
```

---

## 🚀 Training the Models

### GAN-based models
```bash
python -m scripts.train_funiegan
python -m scripts.train_ucolor
python -m scripts.train_pugan
```

### CNN + Transformer model
```bash
python -m scripts.train_utrans
```

### Self-supervised model (WaterNet)
```bash
python -m scripts.train_waternet
```

Each script automatically saves:
- Model checkpoints (`ckpts/best.pt`)
- Training logs
- Sample outputs (`samples/epoch_xx.png`)

---

## 📈 Evaluation

All models were evaluated using:

- **PSNR** (Peak Signal-to-Noise Ratio)
- **SSIM** (Structural Similarity Index)
- **LPIPS** (Perceptual similarity)

Run evaluation:

```bash
python -m scripts.eval_paired_metrics
```

Results are stored in:

```
outputs/eval_<model>_MIXED_Test_512/metrics_MIXED_512.csv
```

---

## 💻 Experimental Environment

The experiments were executed on:

| Component | Specification |
|----------|--------------|
| CPU | Intel Core i5-12450H |
| GPU | NVIDIA RTX 4060 (8 GB GDDR6, CUDA 12.0) |
| RAM | 16 GB DDR5 |
| OS | Windows 11 (64-bit) |
| Frameworks | PyTorch 2.1, torchvision 0.16 |

---

## 🧠 Experimental Workflow

1. **Dataset preprocessing**  
   - Normalization + resizing to 512×512  
   - Paired structure: input → target  

2. **Supervised training**  
   - Losses: L1, perceptual, adversarial  
   - Automatic checkpointing and early stopping  

3. **Quantitative evaluation**  
   - PSNR, SSIM, LPIPS  
   - Comparison across EUVP-dark, EUVP-scenes, UIEB subsets  

4. **Comparative analysis**  
   - Training efficiency  
   - Perceptual quality  
   - Generalization behavior  

---