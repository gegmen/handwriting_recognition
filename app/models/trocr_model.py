"""
Модель TrOCR — загрузка и кэширование
"""

import streamlit as st
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from app.config import MODEL_PATH, DEVICE


@st.cache_resource
def get_trocr_model():
    """Загружает модель один раз и кэширует её"""
    
    # Загружаем модель без лишних сообщений
    processor = TrOCRProcessor.from_pretrained(MODEL_PATH)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    
    # Можно оставить только одно тихое сообщение (по желанию)
    # st.success("Модель загружена", icon="✅")
    
    return processor, model