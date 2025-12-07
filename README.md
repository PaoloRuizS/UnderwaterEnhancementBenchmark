# 🌊 Underwater Image Enhancement — GAN vs CNN Comparative Study

Este repositorio contiene el código, modelos y scripts desarrollados para la **comparativa experimental de arquitecturas de mejora de imágenes submarinas**, incluyendo redes **Generativas Adversarias (GANs)** y **redes basadas en CNNs**.  
El trabajo forma parte de un proyecto de investigación orientado a analizar el rendimiento, estabilidad y realismo visual de diferentes enfoques de *Underwater Image Enhancement (UIE)*.

---

## 📘 Descripción general

El objetivo del proyecto es evaluar de manera controlada cinco arquitecturas representativas:

| Tipo | Modelo | Descripción breve |
|------|---------|------------------|
| **GAN** | **FUnIE-GAN** | Red U-Net con discriminador tipo PatchGAN, orientada a la mejora rápida de imágenes submarinas. |
| **GAN** | **Ucolor** | Modelo con atención de color y arquitectura encoder–decoder mejorada. |
| **GAN** | **PUGAN** | GAN perceptual con refinamiento progresivo y pérdida basada en VGG19. |
| **CNN** | **U-Trans** | Arquitectura híbrida CNN + Transformer, con aprendizaje supervisado. |
| **CNN** | **WaterNet** | Modelo auto-supervisado que fusiona múltiples correcciones internas (WB, GC, HE). |

Cada modelo fue entrenado sobre un conjunto unificado de datos denominado **MIXED_512**, derivado de las bases **EUVP** y **UIEB**, con estructura pareada (*input / target*) y resolución homogénea de **512×512 píxeles**.

---

## 🧩 Estructura del proyecto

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
│   └── raw/  → Datasets originales (EUVP, UIEB, RUIE)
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

## ⚙️ Instalación y entorno

### 1️⃣ Requisitos

- **Python 3.10+**
- **CUDA 12.0+** (opcional, pero recomendado)
- **PyTorch 2.1+**
- Anaconda / Miniconda (para crear el entorno virtual)

### 2️⃣ Instalación de dependencias

```bash
conda create -n underwater python=3.10
conda activate underwater
pip install -r requirements.txt
```

### 3️⃣ Comprobación de GPU
```bash
nvidia-smi
```

---

## 🚀 Entrenamiento de modelos

### 🔹 FUnIE-GAN / Ucolor / PUGAN
```bash
python -m scripts.train_funiegan
python -m scripts.train_ucolor
python -m scripts.train_pugan
```

### 🔹 U-Trans (CNN + Transformer)
```bash
python -m scripts.train_utrans
```

### 🔹 WaterNet (Auto-supervisado)
```bash
python -m scripts.train_waternet
```

Cada script guarda automáticamente:
- Checkpoints (`ckpts/best.pt`)
- Logs de entrenamiento
- Ejemplos visuales (`samples/epoch_XX.png`)

---

## 📈 Evaluación de resultados

Los modelos se evalúan mediante tres métricas principales:

- **PSNR (Peak Signal-to-Noise Ratio)**  
- **SSIM (Structural Similarity Index)**  
- **LPIPS (Learned Perceptual Image Patch Similarity)**  

Ejemplo de ejecución:
```bash
python -m scripts.eval_paired_metrics
```

Los resultados se guardan automáticamente en:
```
outputs/eval_<modelo>_MIXED_Test_512/metrics_MIXED_512.csv
```

---

## 💻 Entorno de ejecución

Los experimentos se realizaron en un **Acer Nitro AN515-58**, con las siguientes especificaciones:

| Componente | Especificación |
|-------------|----------------|
| **CPU** | Intel® Core™ i5-12450H (8 núcleos, 12 hilos, 2.5–4.4 GHz) |
| **GPU** | NVIDIA GeForce RTX™ 4060 (8 GB GDDR6, CUDA 12.0) |
| **RAM** | 16 GB DDR5 |
| **OS** | Windows 11 Home (64 bits) |
| **Frameworks** | PyTorch 2.1, torchvision 0.16, CUDA 12.0 |

---

## 🧠 Estructura experimental

El flujo de trabajo general seguido en la comparativa fue:

1. **Preprocesamiento de datos**  
   - Normalización y redimensionado (256×256 → 512×512)  
   - Estructura pareada `input / target`

2. **Entrenamiento supervisado (GANs y CNNs)**  
   - Control de pérdidas (L1, perceptual, adversarial)  
   - Checkpoints automáticos y early stopping

3. **Evaluación cuantitativa y visual**  
   - Métricas: PSNR, SSIM, LPIPS  
   - Comparativas por subdataset: EUVP-dark, EUVP-scenes, UIEB

4. **Análisis comparativo**  
   - Eficiencia de entrenamiento  
   - Calidad perceptual y generalización

---

## 📚 Referencias

- Anwar, S., Li, C., & Porikli, F. (2020). *Deep Underwater Image Enhancement*.  
  Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).

- Li, C., Guo, J., Guo, C., et al. (2021). *Underwater Image Enhancement via Medium Transmission-Guided Multi-Color Space Embedding*. IEEE TIP.

- Isola, P., Zhu, J. Y., Zhou, T., & Efros, A. A. (2017). *Image-to-Image Translation with Conditional Adversarial Networks*. CVPR.

---

## 👨‍💻 Autor

**Paolo R. Stocchetti**  
Universidad [Nombre de la Universidad]  
Proyecto de Fin de Máster — *Comparativa de modelos de mejora de imágenes submarinas*  
2025

---

## 🧾 Licencia

Este proyecto se distribuye bajo licencia **MIT**, permitiendo su libre uso, modificación y redistribución con fines académicos y de investigación.
