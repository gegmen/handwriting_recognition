"""
Предобработка изображений с использованием OpenCV
"""

import cv2
import numpy as np
from PIL import Image


def preprocess_image(image: Image.Image) -> Image.Image:
    """
    Полная предобработка:
    1. Перевод в grayscale
    2. Улучшение контраста (CLAHE)
    """
    # PIL → OpenCV
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # В grayscale
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    
    # CLAHE — лучшее улучшение контраста для рукописного текста
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Обратно в PIL
    return Image.fromarray(enhanced).convert("RGB")