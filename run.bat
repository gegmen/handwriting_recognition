@echo off
chcp 65001 >nul
echo ================================================
echo    Запуск веб-приложения HTR
echo ================================================

call venv\Scripts\activate.bat

streamlit run app\main.py

pause