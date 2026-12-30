# ArquiteturAI

Aplicação em **Streamlit** e notebooks de análise/modelagem de Machine Learning para predição de métricas de iluminação natural (**UDI — Useful Daylight Illuminance**: `UDI`, `UDI_more` e `UDI_less`) a partir de parâmetros arquitetônicos de fachada e sombreamento.

## Funcionalidades

- **Análise Exploratória (`eda.ipynb`)**: investigação das distribuições e correlações dos parâmetros geométricos e de iluminação natural.
- **Treinamento (`RandomForest.ipynb`)**: treinamento e avaliação de modelos `DecisionTreeRegressor` e `RandomForestRegressor`.
- **Validador Interativo (`app.py`)**:
  - Upload de arquivos `.csv` (vírgula ou `;`), `.xls` e `.xlsx`.
  - Seleção entre **Decision Tree** e **Random Forest** (carregados automaticamente com cache da raiz ou de `modelos.zip`).
  - Cálculo de **R²**, **MAE** e **RMSE**, tabela comparativa, gráfico de dispersão com linha de referência ideal ($y = x$) e exportação dos resultados em CSV.

## Variáveis de Entrada

| Feature | Descrição |
| :--- | :--- |
| `WWR` | Window-to-Wall Ratio (razão janela/parede) |
| `Tvis` | Transmitância visível do vidro |
| `N_aletas` | Número de aletas/brises |
| `angulo` | Ângulo de inclinação das aletas |
| `largura` | Largura das aletas |
| `direcao` | Orientação/direção da fachada |

**Targets disponíveis:** `UDI`, `UDI_more`, `UDI_less`.

## Como Executar Localmente

```bash
git clone https://github.com/talesnobre/ArquiteturAI.git
cd ArquiteturAI

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Estrutura do Projeto

```text
ArquiteturAI/
├── app.py                                   # Aplicação Streamlit de validação
├── eda.ipynb                                # Análise exploratória dos dados
├── RandomForest.ipynb                       # Treinamento de Decision Tree e Random Forest
├── data/
│   ├── basededados.xls                      # Dataset completo (CSV separado por ';')
│   └── df_udi.csv                           # Dataset tratado para UDI
├── best_decision_tree_model*.pkl            # Modelos Decision Tree treinados
├── modelos.zip                              # Modelos Random Forest compactados
└── requirements.txt
```

## Licença

Distribuído sob a licença MIT. Consulte [`LICENSE`](./LICENSE) para mais detalhes.
