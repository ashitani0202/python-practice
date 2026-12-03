# プロジェクト名

## 概要
このプロジェクトの概要を記載します。

## 動作環境
- OS：Windows 11
- Python：3.12以上
- パッケージ管理：uv

## 使用ライブラリ
- matplotlib
- pandas
- seaborn
- timm
- torch
- torchvision
- scikit-learn
- tqdm
- openpyxl

## 環境構築

### 1. リポジトリのClone
```bash
git clone リポジトリURL  
cd プロジェクト名  

uv sync

uv run python -m image_classifier.classifier