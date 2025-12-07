# utils/metrics.py
import numpy as np
import cv2

# ----------------------------
# UIQM (Underwater Image Quality Measure)
# ----------------------------
def getUIQM(img):
    """
    Calcula la métrica UIQM (Underwater Image Quality Measure)
    basada en tres componentes: colorfulness, sharpness y contrast.
    """
    img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = img.astype(np.float32)

    # --- 1. UICM (colorfulness) ---
    r, g, b = cv2.split(img)
    rg = r - g
    yb = 0.5 * (r + g) - b
    uicm = np.sqrt(np.mean(rg ** 2) + np.mean(yb ** 2))

    # --- 2. UISM (sharpness) ---
    gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    uism = np.std(lap)

    # --- 3. UIConM (contrast) ---
    gray_norm = gray / 255.0
    uiconm = gray_norm.max() - gray_norm.min()

    # --- Combinación ponderada ---
    uiqm = (0.0282 * uicm) + (0.2953 * uism) + (3.5753 * uiconm)
    return float(uiqm)


# ----------------------------
# UCIQE (Underwater Color Image Quality Evaluation)
# ----------------------------
def getUCIQE(img):
    """
    Calcula la métrica UCIQE (Underwater Color Image Quality Evaluation)
    basada en la saturación, el contraste y el brillo medio.
    """
    img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img
    img = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(img)

    chroma = np.sqrt(A ** 2 + B ** 2)
    con_L = np.std(L / 255.0)
    mean_chroma = np.mean(chroma)
    std_chroma = np.std(chroma)

    # Coeficientes empíricos propuestos en el paper original
    uciqe = (0.4680 * std_chroma / 255.0) + (0.2745 * con_L) + (0.2576 * (mean_chroma / 255.0))
    return float(uciqe)
