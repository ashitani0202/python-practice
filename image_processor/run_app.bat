@echo off

if not exist "venv" (
    echo ERROR:There is no demo environment.
) else (

    REM Move to demo environment
    vision_env\Scripts\activate.bat

    REM Demo App Execution
    python src/main.py

    REM Move to normal environment
    vision_env\Scripts\deactivate.bat
)
