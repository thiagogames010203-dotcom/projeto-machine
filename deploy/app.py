"""App de previsão do valor de imóveis (California Housing), publicado no Hugging Face Spaces."""
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd

from features import RAW_COLS  # noqa: F401  (necessário para carregar o pipeline salvo)

BASE = Path(__file__).parent
bundle = joblib.load(BASE / "model.joblib")
MODEL = bundle["model"]
META = bundle["meta"]
METRICAS = META["metricas_teste"]
MAE = METRICAS["MAE"]

# Rótulo em português -> valor usado no treino
PROXIMIDADE = {
    "Até 1h do oceano": "<1H OCEAN",
    "Interior": "INLAND",
    "Perto do oceano": "NEAR OCEAN",
    "Baía de San Francisco": "NEAR BAY",
    "Ilha": "ISLAND",
}

# Cidades de referência: (latitude, longitude, proximidade)
CIDADES = {
    "San Francisco": (37.77, -122.42, "Baía de San Francisco"),
    "Oakland": (37.80, -122.27, "Baía de San Francisco"),
    "San Jose": (37.34, -121.89, "Até 1h do oceano"),
    "Los Angeles": (34.05, -118.24, "Até 1h do oceano"),
    "Santa Monica": (34.02, -118.49, "Perto do oceano"),
    "San Diego": (32.72, -117.16, "Perto do oceano"),
    "Sacramento": (38.58, -121.49, "Interior"),
    "Fresno": (36.74, -119.79, "Interior"),
    "Bakersfield": (35.37, -119.02, "Interior"),
}

# Exemplos: cidade, idade, renda (US$ mil), domicílios, cômodos, quartos, pessoas
EXEMPLOS = {
    "San Francisco": ("San Francisco", 45, 90, 450, 4.8, 1.1, 2.3),
    "Fresno": ("Fresno", 20, 30, 350, 5.5, 1.1, 3.0),
    "San Diego, alta renda": ("San Diego", 15, 120, 300, 7.0, 1.0, 2.6),
}


def brl(valor):
    """Formata número no padrão brasileiro: 201935 -> 201.935"""
    return f"{valor:,.0f}".replace(",", ".")


def cartao(valor, cidade=None):
    baixo, alto = max(valor - MAE, 0), valor + MAE
    local = f"<span class='res-local'>{cidade}</span>" if cidade else ""
    aviso = ""
    if valor >= 450_000:
        aviso = ("<p class='res-aviso'>Perto do limite de US$ 500 mil dos dados de treino. "
                 "O valor real pode ser maior.</p>")
    return f"""
    <div class="res">
      <div class="res-rotulo">Valor mediano estimado {local}</div>
      <div class="res-valor"><span>US$</span> {brl(valor)}</div>
      <div class="res-faixa">Intervalo provável: US$ {brl(baixo)} a {brl(alto)}</div>
      {aviso}
    </div>
    """


def prever(cidade, latitude, longitude, proximidade, idade, renda_mil, domicilios,
           comodos_por_casa, quartos_por_casa, pessoas_por_casa):
    if not domicilios or domicilios < 1:
        raise gr.Error("O número de domicílios precisa ser pelo menos 1.")
    if quartos_por_casa > comodos_por_casa:
        raise gr.Error("Quartos por casa não pode ser maior que cômodos por casa.")

    # O modelo foi treinado com totais do quarteirão; convertemos as médias por casa em totais.
    linha = pd.DataFrame([{
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": idade,
        "total_rooms": comodos_por_casa * domicilios,
        "total_bedrooms": quartos_por_casa * domicilios,
        "population": pessoas_por_casa * domicilios,
        "households": domicilios,
        "median_income": renda_mil / 10,  # o dataset usa dezenas de milhares de US$
        "ocean_proximity": PROXIMIDADE[proximidade],
    }])
    valor = max(float(MODEL.predict(linha)[0]), 15_000)  # 15 mil = menor valor do dataset

    # Só mostra o nome da cidade se as coordenadas ainda forem as dela
    if cidade in CIDADES:
        lat_c, lon_c, _ = CIDADES[cidade]
        if abs(lat_c - latitude) > 0.05 or abs(lon_c - longitude) > 0.05:
            cidade = None
    return cartao(valor, cidade)


def preencher_cidade(cidade):
    lat, lon, prox = CIDADES[cidade]
    return lat, lon, prox


def carregar_exemplo(nome):
    cidade, idade, renda, dom, com, qua, pes = EXEMPLOS[nome]
    lat, lon, prox = CIDADES[cidade]
    return cidade, lat, lon, prox, idade, renda, dom, com, qua, pes


R2 = f"{METRICAS['R²']:.2f}".replace(".", ",")
SOBRE = f"""
<dl class="sobre">
  <div><dt>Modelo</dt><dd>{META['modelo']}</dd></div>
  <div><dt>Erro médio</dt><dd>US$ {brl(MAE)}</dd></div>
  <div><dt>R²</dt><dd>{R2}</dd></div>
  <div><dt>Dados</dt><dd>Censo 1990</dd></div>
</dl>
<p class="nota">
  Treinado com {brl(META['n_treino'])} quarteirões da Califórnia. Os valores são de 1990 e
  limitados a US$ 500 mil, por isso servem para comparar regiões, não para avaliar um imóvel hoje.
  Os campos descrevem o quarteirão inteiro (média das casas), não uma casa específica.
</p>
"""

CSS = """
.gradio-container { max-width: 1040px !important; margin: 0 auto !important; }
#topo { padding: 8px 0 4px; }
#topo .sobretitulo { font-size: 12px; letter-spacing: .08em; text-transform: uppercase;
  color: var(--body-text-color-subdued); margin: 0 0 6px; }
#topo h1 { font-family: 'Source Serif 4', Georgia, serif; font-weight: 600; font-size: 34px;
  line-height: 1.15; margin: 0 0 8px; }
#topo p.lead { color: var(--body-text-color-subdued); font-size: 15px; max-width: 620px; margin: 0; }
.secao { font-size: 12px; letter-spacing: .06em; text-transform: uppercase; font-weight: 600;
  color: var(--body-text-color-subdued); margin: 10px 0 -4px; }
.res { border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 22px 22px 18px;
  background: var(--block-background-fill); }
.res-rotulo { font-size: 13px; color: var(--body-text-color-subdued); }
.res-local { color: var(--body-text-color); font-weight: 600; margin-left: 4px; }
.res-local::before { content: "· "; color: var(--body-text-color-subdued); font-weight: 400; }
.res-valor { font-family: 'Source Serif 4', Georgia, serif; font-size: 44px; font-weight: 600;
  line-height: 1.1; margin: 6px 0 8px; font-variant-numeric: tabular-nums; }
.res-valor span { font-size: 22px; font-weight: 400; color: var(--body-text-color-subdued); }
.res-faixa { font-size: 14px; color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }
.res-aviso { margin: 14px 0 0; padding-top: 12px; border-top: 1px solid var(--border-color-primary);
  font-size: 13px; color: var(--body-text-color-subdued); }
.sobre { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px 16px; margin: 4px 0 12px; }
.sobre dt { font-size: 12px; color: var(--body-text-color-subdued); }
.sobre dd { margin: 2px 0 0; font-weight: 600; font-variant-numeric: tabular-nums; }
.nota { font-size: 13px; line-height: 1.5; color: var(--body-text-color-subdued); margin: 0; }
#exemplos { gap: 6px !important; flex-wrap: wrap; }
#exemplos button { flex: 0 0 auto !important; min-width: 0 !important; }
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.emerald,
    neutral_hue=gr.themes.colors.stone,
    radius_size=gr.themes.sizes.radius_sm,
    font=[gr.themes.GoogleFont("Source Sans 3"), "system-ui", "sans-serif"],
).set(
    button_primary_background_fill="*primary_700",
    button_primary_background_fill_hover="*primary_800",
    button_primary_background_fill_dark="*primary_600",
    button_primary_background_fill_hover_dark="*primary_500",
    slider_color="*primary_700",
    slider_color_dark="*primary_500",
)
HEAD = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
        'family=Source+Serif+4:opsz,wght@8..60,600&display=swap">')

def secao(titulo):
    return gr.HTML(f"<p class='secao'>{titulo}</p>", padding=False)


with gr.Blocks(title="Valor de imóveis · Califórnia") as demo:
    gr.HTML("""
      <header id="topo">
        <p class="sobretitulo">FECAF · Machine Learning · Trabalho final</p>
        <h1>Estimador de valor de imóveis</h1>
        <p class="lead">Informe a localização e o perfil de um quarteirão da Califórnia para
        estimar o valor mediano das casas.</p>
      </header>
    """, padding=False)

    with gr.Row(equal_height=False):
        with gr.Column(scale=3):
            secao("Localização")
            with gr.Row():
                cidade = gr.Dropdown(list(CIDADES), value="Los Angeles", label="Cidade de referência")
                proximidade = gr.Dropdown(list(PROXIMIDADE), value="Até 1h do oceano",
                                          label="Proximidade do oceano")
            with gr.Row():
                latitude = gr.Slider(32.5, 42.0, value=34.05, step=0.01, label="Latitude")
                longitude = gr.Slider(-124.4, -114.3, value=-118.24, step=0.01, label="Longitude")

            secao("Perfil do quarteirão")
            with gr.Row():
                renda = gr.Slider(5, 150, value=35, step=1, label="Renda (US$ mil/ano)")
                idade = gr.Slider(1, 52, value=29, step=1, label="Idade das casas (anos)")
            with gr.Row():
                comodos = gr.Slider(1, 12, value=5.2, step=0.1, label="Cômodos por casa")
                quartos = gr.Slider(0.5, 4, value=1.05, step=0.05, label="Quartos por casa")
            with gr.Row():
                pessoas = gr.Slider(1, 8, value=2.9, step=0.1, label="Moradores por casa")
                domicilios = gr.Number(value=400, precision=0, minimum=1, label="Domicílios no quarteirão")

            botao = gr.Button("Calcular estimativa", variant="primary")

        with gr.Column(scale=2):
            secao("Resultado")
            saida = gr.HTML(padding=False)
            secao("Experimente")
            with gr.Row(elem_id="exemplos"):
                botoes_exemplo = [gr.Button(nome, size="sm", variant="secondary") for nome in EXEMPLOS]
            secao("Sobre o modelo")
            gr.HTML(SOBRE, padding=False)

    entradas = [cidade, latitude, longitude, proximidade, idade, renda, domicilios,
                comodos, quartos, pessoas]
    campos_exemplo = [cidade, latitude, longitude, proximidade, idade, renda, domicilios,
                      comodos, quartos, pessoas]

    cidade.input(preencher_cidade, inputs=cidade, outputs=[latitude, longitude, proximidade])
    botao.click(prever, inputs=entradas, outputs=saida)
    for b, nome in zip(botoes_exemplo, EXEMPLOS):
        b.click(lambda n=nome: carregar_exemplo(n), outputs=campos_exemplo).then(
            prever, inputs=entradas, outputs=saida)
    demo.load(prever, inputs=entradas, outputs=saida)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=HEAD, footer_links=[])
