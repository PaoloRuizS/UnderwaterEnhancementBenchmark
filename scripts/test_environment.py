import torch
import cv2
import sys

print("✅ Entorno cargado correctamente")
print("Versión de Python:", sys.version)
print("Versión de Torch:", torch.__version__)
print("CUDA disponible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU detectada:", torch.cuda.get_device_name(0))
else:
    print("⚠️  No se detectó GPU")

# Prueba básica de OpenCV
img = cv2.imread("data/input/prueba.jpg")
if img is None:
    print("🖼️ No se encontró una imagen en data/input/, pero OpenCV funciona correctamente.")
else:
    print("Imagen cargada con éxito:", img.shape)
