@echo off
REM =====================================================
REM Python 仮想環境を作成して requirements.txt をインストールする
REM =====================================================

REM 仮想環境名
set ENV_NAME=venv

REM 仮想環境がなければ作成
if not exist "%ENV_NAME%" (
    echo Creating virtual environment "%ENV_NAME%"...
    python -m venv %ENV_NAME%
) else (
    echo Virtual environment "%ENV_NAME%" already exists.
)

REM 仮想環境を有効化
call %ENV_NAME%\Scripts\activate.bat

REM pip を最新に更新
python -m pip install --upgrade pip

REM requirements.txt が存在するか確認
if exist requirements.txt (
    echo Installing dependencies from requirements.txt...
    pip install -r requirements.txt
) else (
    echo ERROR: requirements.txt not found.
)

REM 仮想環境を無効化
deactivate

echo Done.
pause
