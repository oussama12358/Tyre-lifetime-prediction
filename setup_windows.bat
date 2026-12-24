@echo off
REM One-shot Windows setup: venv + dependencies + data + training (fast mode optional: setup_windows.bat fast)
python -m venv .venv || goto :err
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :err
if "%1"=="fast" (set MODE=--mode fast) else (set MODE=)
python scripts\generate_data.py %MODE% || goto :err
python scripts\train.py %MODE% || goto :err
python scripts\evaluate.py %MODE% || goto :err
echo.
echo Setup complete. Launch the dashboard with:  streamlit run app\Home.py
goto :eof
:err
echo Setup failed. See messages above.
exit /b 1
