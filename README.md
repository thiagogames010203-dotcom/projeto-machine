# Trabalho Final ML/DL: Previsão do valor de imóveis (California Housing)

FECAF · Gestão de Tecnologia · Machine Learning / Deep Learning

Regressão supervisionada que prevê o valor mediano das casas de um quarteirão da Califórnia.
Comparamos Ridge, Random Forest e XGBoost; o **XGBoost** venceu (RMSE ≈ US$ 42,9 mil, R² = 0,86
no teste) e foi publicado como app no Hugging Face Spaces.

## Estrutura

```
trabalho-ml-imoveis/
├── data/housing.csv              # dataset (20.640 linhas)
├── notebook/trabalho_final.ipynb # EDA → features → divisão → modelos → comparação → escolha
├── deploy/                       # tudo que vai para o Hugging Face Space
│   ├── app.py                    # interface Gradio
│   ├── features.py               # engenharia de features (usada pelo notebook e pelo app)
│   ├── model.joblib              # pipeline treinado (gerado pelo notebook)
│   ├── requirements.txt          # versões fixas
│   └── README.md                 # configuração do Space (cabeçalho YAML)
├── DECISOES.md                   # cada decisão com a justificativa
├── ROTEIRO_APRESENTACAO.md       # divisão das falas + perguntas prováveis
└── requirements.txt              # ambiente local
```

## Rodar localmente

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook notebook/trabalho_final.ipynb   # roda tudo e regera deploy/model.joblib (~7 min)
cd deploy; python app.py                          # abre em http://127.0.0.1:7860
```

> No Windows, se der erro de "filename too long" ao instalar ou rodar, crie o `venv` num caminho
> curto (ex.: `C:\venvs\ml`).

## Publicar no Hugging Face Spaces (passo a passo)

1. Crie uma conta gratuita em https://huggingface.co (se ainda não tiver).
2. Clique na foto de perfil → **New Space**.
   - **Space name:** ex. `previsao-imoveis`
   - **SDK:** **Gradio** · **Template:** Blank
   - **Hardware:** CPU basic (gratuito) · **Visibility:** Public
   - Clique em **Create Space**.
3. Na página do Space, vá em **Files** → **Add file** → **Upload files** e envie **os 5 arquivos da
   pasta `deploy/`**: `app.py`, `features.py`, `model.joblib`, `requirements.txt` e `README.md`
   (substitui o README criado automaticamente; ele contém a configuração do Space).
4. Clique em **Commit changes to main**. O Space começa a construir (aba **Logs**), o que leva ~2 a 4 minutos.
5. Quando aparecer **Running**, o app estará em `https://huggingface.co/spaces/<usuario>/previsao-imoveis`.
   **Esse é o link para entregar no AVA.**

Alternativa via git (se preferirem):
```powershell
git clone https://huggingface.co/spaces/<usuario>/previsao-imoveis
```
Copie os 5 arquivos de `deploy/` para a pasta clonada, depois `git add .`, `git commit -m "deploy"`
e `git push` (a senha pedida é um *access token* criado em Settings → Access Tokens, com permissão *write*).

**Se o build falhar:** abra a aba **Logs**. O erro mais comum é versão de biblioteca; o
`requirements.txt` já está com as versões exatas usadas no treino.

## Entrega no AVA
- `notebook/trabalho_final.ipynb` (já executado, com todos os gráficos e resultados)
- Link do Space
