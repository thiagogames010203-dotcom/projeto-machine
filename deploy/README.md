---
title: Previsão de Valor de Imóveis
emoji: 🏠
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Previsão do valor de imóveis na Califórnia

Trabalho Final de Machine Learning (FECAF, Gestão de Tecnologia).

Modelo **XGBoost** treinado no dataset *California Housing* (censo de 1990) para prever o valor
mediano das casas de um quarteirão. Desempenho no conjunto de teste: RMSE ≈ US$ 42,9 mil,
MAE ≈ US$ 26,9 mil, R² = 0,86.

Arquivos:
- `app.py`: interface Gradio
- `features.py`: engenharia de features (necessário para carregar o modelo)
- `model.joblib`: pipeline treinado (pré-processamento + XGBoost)
