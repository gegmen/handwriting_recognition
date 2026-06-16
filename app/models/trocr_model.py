import streamlit as st
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from app.config import MODEL_PATH, DEVICE

@st.cache_resource
def get_trocr_model():
    
    processor = TrOCRProcessor.from_pretrained(MODEL_PATH)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    
    return processor, model