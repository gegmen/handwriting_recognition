"""
Главный файл веб-приложения
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from PIL import Image

from app.config import APP_TITLE, APP_DESCRIPTION, DEVICE
from app.models.trocr_model import get_trocr_model
from app.services.preprocessing import preprocess_image
from app.services.inference import recognize_text
from app.services.metrics import calculate_metrics


def main():
    st.set_page_config(
        page_title="HTR — Распознавание рукописного текста",
        page_icon="✍️",
        layout="wide"
    )

    st.title(APP_TITLE)
    st.markdown(APP_DESCRIPTION)
    st.caption(f"Модель: TrOCR | Устройство: **{DEVICE.upper()}**")

    # Кнопка "Новый запрос" в боковой панели
    with st.sidebar:
        if st.button("🔄 Новый запрос", use_container_width=True, type="secondary"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

    processor, model = get_trocr_model()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📤 Загрузка изображения")
        uploaded_file = st.file_uploader(
            "Выберите фото или скан рукописного текста",
            type=["jpg", "jpeg", "png"],
            help="Поддерживаются изображения с русским рукописным текстом"
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Загруженное изображение", use_container_width=True)

            ground_truth = st.text_area(
                "Введите правильный текст (для расчёта метрик)",
                height=120,
                placeholder="Например: ибо"
            )

            if st.button("🚀 Распознать текст", type="primary", use_container_width=True):
                with st.spinner("Идёт распознавание..."):
                    enhanced = preprocess_image(image)
                    recognized_text = recognize_text(enhanced, processor, model)

                    with col2:
                        st.subheader("📝 Результат распознавания")
                        st.text_area("", recognized_text, height=180)

                        st.download_button(
                            label="📥 Скачать .txt",
                            data=recognized_text,
                            file_name="recognized_text.txt",
                            mime="text/plain",
                            use_container_width=True
                        )

                        if ground_truth.strip():
                            metrics = calculate_metrics([ground_truth], [recognized_text])
                            st.subheader("📊 Метрики для этого изображения")
                            mcol1, mcol2 = st.columns(2)
                            mcol1.metric("CER", f"{metrics['CER']}%")
                            mcol2.metric("WER", f"{metrics['WER']}%")

if __name__ == "__main__":
    main()