# Decisões do projeto e justificativas

O critério "Decisões justificadas" vale 20 pts, e o enunciado exige que **o grupo explique cada
decisão**. Este documento reúne cada escolha, o porquê e a pergunta que o professor pode fazer.
Todos os números vêm do notebook (`notebook/trabalho_final.ipynb`, semente 42).

---

## 1. Problema e dataset

| Decisão | Justificativa |
|---|---|
| **California Housing** (20.640 quarteirões, 10 colunas) | Dataset tabular clássico e público, com tamanho bom para treinar em minutos. Tem os "problemas reais" que o trabalho pede: valores faltantes, variável categórica, escalas diferentes, assimetria e multicolinearidade. |
| **Regressão** (prever `median_house_value` em US$) | O alvo é um número contínuo. |
| Versão com `ocean_proximity` e faltantes (livro do Géron), não a do `sklearn` | A versão do sklearn vem limpa e só numérica, e daria pouco a mostrar na EDA e na engenharia de features. |

**Pergunta provável:** *"Por que não um problema de classificação?"*
O alvo é contínuo; transformar em classes (barato/caro) jogaria informação fora. O enunciado aceita
regressão e cita RMSE como métrica.

---

## 2. EDA: o que encontramos e o que fizemos com isso

| Achado | Ação |
|---|---|
| `total_bedrooms` tem 207 faltantes (~1%) | Imputar pela **mediana** dentro do pipeline. Descartar perderia dados; a mediana é robusta a outliers (a distribuição é assimétrica). |
| Contagens (`total_rooms`, `population`...) com cauda longa | `log1p` antes de padronizar. Reduz o peso de quarteirões gigantes no modelo linear. |
| Escalas muito diferentes (renda 0–15, cômodos até 39 mil) | `StandardScaler`. Obrigatório para o Ridge, já que a penalização L2 depende da escala; neutro para árvores. |
| `median_income` tem a maior correlação com o alvo (0,69) | Confirma que a renda é o principal fator; aparece entre as mais importantes no modelo final. |
| Totais muito correlacionados entre si (> 0,85) | Criar **razões por domicílio** (ver seção 3) e usar **Ridge** (regularização estabiliza coeficientes com multicolinearidade). |
| Preço alto no litoral (mapa) | Criar **distâncias até SF e LA**. |
| Alvo capado em US$ 500.001 (992 quarteirões ≥ US$ 500 mil, 4,8%) | **Mantivemos** esses dados, porque removê-los faria o app errar ainda mais em áreas caras. Tratamos como **limitação** e o app mostra um aviso perto do teto. |
| `ocean_proximity` com 5 categorias (ISLAND só 5 linhas) | One-hot com `handle_unknown="ignore"`, para não quebrar se uma categoria rara faltar num fold. |

---

## 3. Engenharia de features

| Feature nova | Ideia | Correlação com o alvo |
|---|---|---|
| `rooms_per_household` | tamanho médio das casas | +0,15 (maior que qualquer total original) |
| `bedrooms_per_room` | proporção de quartos; casas com mais "outros cômodos" são de padrão mais alto | **−0,26** (a mais forte depois da renda) |
| `population_per_household` | adensamento | ~0 linear; mantida para interações nas árvores |
| `dist_sf_km`, `dist_la_km` | distância (Haversine) até os dois polos caros | −0,13 (LA); a relação é **não linear** (perto de SF **ou** de LA = caro) e as árvores aproveitam |

**Por que tudo dentro de um `Pipeline`?**
1. **Sem vazamento de dados:** mediana, média e desvio são calculados só no treino de cada fold.
2. **O deploy usa exatamente a mesma transformação:** salvamos o pipeline inteiro, e o app só envia as colunas originais.

---

## 4. Divisão treino/teste

| Decisão | Justificativa |
|---|---|
| **80/20** | 4.128 linhas de teste já dão estimativa estável; 16.512 para treinar e validar. Com dataset deste tamanho, 80/20 é o padrão e não falta dado para nenhum lado. |
| **Estratificada por quintis do preço** | Regressão não tem classes; estratificar por faixas de preço garante que treino e teste tenham a mesma proporção de imóveis baratos e caros (conferido: 20% em cada quintil nos dois conjuntos). |
| **Validação cruzada 5-fold no treino** para tuning e escolha | O teste é usado **uma única vez** no final; se escolhêssemos pelo teste, a métrica final seria otimista. |
| `random_state = 42` | Reprodutibilidade: rodar de novo dá os mesmos números. |

---

## 5. Métricas

| Métrica | Papel | Por quê |
|---|---|---|
| **RMSE** | **principal**, usada no tuning e na escolha | Mesma unidade do alvo (US$), fácil de comunicar. Penaliza mais os erros grandes, e errar US$ 200 mil num imóvel é muito pior que errar US$ 10 mil em vários. |
| MAE | complementar | "Erro típico" em US$, menos sensível a outliers. É o que o app mostra como faixa de erro. |
| R² | complementar | Fração da variação explicada; permite comparar com o baseline (R² = 0). |
| MAPE | complementar | Erro percentual; facilita comparar imóveis baratos e caros. |

**Pergunta provável:** *"Por que não accuracy?"* Accuracy é métrica de classificação; aqui o alvo é contínuo.

---

## 6. Modelos e hiperparâmetros

### Por que esses três modelos?
Cobrem as três famílias principais, da mais simples à mais complexa:
- **Ridge (linear):** referência simples e interpretável. Mostra quanto ganhamos com modelos não-lineares.
- **Random Forest (bagging):** muitas árvores independentes em média, robusta e com pouco tuning.
- **XGBoost (boosting):** árvores em sequência corrigindo os erros anteriores; costuma ser o melhor em dados tabulares.
- **Baseline (prever a média):** não conta como modelo, mas prova que os modelos aprendem algo.

### Busca de hiperparâmetros
| Modelo | Método | Espaço de busca | Melhor resultado |
|---|---|---|---|
| Ridge | GridSearch (7 valores) | `alpha` ∈ {0,01; 0,1; 1; 3; 10; 30; 100} | `alpha = 1` |
| Random Forest | RandomizedSearch (12 combinações) | `n_estimators` 150–400, `max_depth` {None, 15, 25}, `min_samples_leaf` 1–5, `max_features` {0,33; 0,5; 0,75; 1,0} | 207 árvores, sem limite de profundidade, `min_samples_leaf = 4`, `max_features = 0,33` |
| XGBoost | RandomizedSearch (25 combinações) | `n_estimators` 300–1200, `learning_rate` 0,01–0,2 (log), `max_depth` 3–9, `min_child_weight` 1–9, `subsample` e `colsample_bytree` 0,6–1,0, `reg_lambda` 0,1–10 (log) | 1175 árvores, `learning_rate ≈ 0,03`, `max_depth = 8`, `min_child_weight = 3`, `subsample ≈ 0,84`, `colsample_bytree ≈ 0,72`, `reg_lambda ≈ 1,07` |

**Por que GridSearch no Ridge e RandomizedSearch nos outros?** O Ridge tem 1 hiperparâmetro, então
testar todos os valores é barato. RF e XGBoost têm 4 a 7, e a grade completa explodiria em
milhares de combinações. A busca aleatória encontra combinações tão boas com bem menos tempo
(~3 min cada aqui).

**O que significam os hiperparâmetros escolhidos do XGBoost?**
- `learning_rate` baixo (0,03) + muitas árvores (1175): cada árvore corrige um pouco, o que dá um aprendizado mais estável e generaliza melhor.
- `max_depth = 8`: árvores de profundidade média, capazes de capturar interações (localização × renda × tamanho).
- `subsample` e `colsample_bytree` < 1: cada árvore vê ~84% das linhas e ~72% das colunas, uma aleatoriedade que reduz overfitting.
- `n_estimators` ficou perto do limite (1200), sinal de que mais árvores ainda poderiam ajudar um pouco. É um próximo passo possível.

---

## 7. Resultados e escolha do modelo

| Modelo | RMSE treino | RMSE CV | RMSE teste | MAE teste | R² teste |
|---|---|---|---|---|---|
| Baseline | 115.552 | 115.555 | 114.756 | 90.884 | 0,00 |
| Ridge | 64.284 | 64.412 | 65.467 | 47.272 | 0,675 |
| Random Forest | 30.637 | 46.286 | 46.771 | 30.064 | 0,834 |
| **XGBoost** | 11.531 | **42.907** | **42.899** | **26.930** | **0,860** |

**Escolhemos o XGBoost porque:**
1. Tem o **menor RMSE na validação cruzada** (o critério definido antes de olhar o teste), e o teste confirma (42.899 ≈ 42.907).
2. Tem **34,5% menos erro que o Ridge e 8% menos que o Random Forest**. A diferença para o RF (~3,4 mil) é maior que a variação entre folds (~1,2 a 1,6 mil), então não é sorte.
3. O arquivo é **leve (4 MB)** e a previsão é instantânea, bom para o deploy.

**Pergunta provável:** *"O XGBoost tem RMSE de treino 11 mil e de CV 43 mil. Isso não é overfitting?"*
Ele memoriza parte do treino, o que é comum em boosting com muitas árvores. Mas overfitting que
importa é **piorar em dados novos**, e o XGBoost tem o **menor erro em dados novos** (CV e teste).
O Ridge não tem esse gap, mas tem underfitting (erro 50% maior).

**Pergunta provável:** *"Por que não usar o modelo mais simples, já que é mais interpretável?"*
O Ridge erra ~US$ 20 mil a mais em média por imóvel. Para recuperar a interpretabilidade usamos a
**importância por permutação**: localização (longitude/latitude), `total_rooms` (que alimenta as
razões criadas) e renda são os fatores principais, o que é coerente com o negócio.

---

## 8. Deploy

| Decisão | Justificativa |
|---|---|
| **Hugging Face Spaces** | Gratuito, gera link público permanente, não precisa de servidor nem cartão de crédito. |
| **Gradio** | É o SDK nativo do Spaces: o formulário sai em poucas linhas de Python e não precisa de Docker. |
| O app pede **médias por casa** (cômodos, quartos, pessoas) + nº de domicílios, e converte em totais | Ninguém sabe o "total de cômodos do quarteirão", mas "5 cômodos por casa" é intuitivo. O app multiplica pelo número de domicílios antes de chamar o modelo. |
| Renda em **US$ mil/ano** (o app divide por 10) | O dataset usa "dezenas de milhares"; para o usuário, "35 mil" é mais claro que "3,5". |
| **Cidade de referência** preenche latitude/longitude | Ninguém sabe a coordenada de cabeça. |
| Mostra **± MAE** e avisa perto do teto de US$ 500 mil | Transparência sobre a incerteza e a limitação conhecida. |
| Versões das bibliotecas **fixadas** no `requirements.txt` | O `model.joblib` só carrega com segurança nas mesmas versões usadas no treino. |

---

## 9. Limitações (é bom citar antes que perguntem)
- **Teto de US$ 500 mil:** o modelo não prevê acima disso e erra mais nessa faixa (MAE de ~58 mil contra ~25 mil nas demais).
- **Dados de 1990:** os valores não refletem o mercado atual. Serve para comparar regiões e demonstrar o método.
- **Unidade é o quarteirão**, não uma casa específica.
- **Uso de IA:** o enunciado permite IA para dúvidas; o grupo deve dominar cada item deste documento.
