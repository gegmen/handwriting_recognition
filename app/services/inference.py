"""
Распознавание текста моделью TrOCR
"""

from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image


def recognize_text(
    image: Image.Image,
    processor: TrOCRProcessor,
    model: VisionEncoderDecoderModel
) -> str:
    """
    Основная функция распознавания
    """
    # Подготовка изображения
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    
    # Перенос на устройство
    device = next(model.parameters()).device
    pixel_values = pixel_values.to(device)

    # Генерация
    generated_ids = model.generate(
        pixel_values,
        max_length=512,
        num_beams=4,
        early_stopping=True
    )

    # Декодирование
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()