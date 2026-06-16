"""
Конфигурация проекта
"""

from pathlib import Path
import torch

BASE_DIR = Path(__file__).parent.parent

# Путь к твоей обученной модели
MODEL_PATH = BASE_DIR / "final_model_opencv_384"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

APP_TITLE = "Распознавание рукописного русского текста"
APP_DESCRIPTION = "Веб-приложение на базе TrOCR"