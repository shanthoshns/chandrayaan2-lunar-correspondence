@echo off
cd /d "%~dp0"
call venv-cuda\Scripts\activate.bat
streamlit run app.py
