from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
ALL_TARGETS = ["UDI", "UDI'", "UDI_more", "UDI_less"]


@st.cache_resource(show_spinner="Carregando modelo...")
def load_model(model_filename: str):
    """Carrega modelo .pkl da raiz ou diretamente de modelos.zip."""
    local_path = BASE_DIR / model_filename
    if local_path.exists():
        return joblib.load(local_path)

    zip_path = BASE_DIR / "modelos.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            if model_filename in zf.namelist():
                with zf.open(model_filename) as model_file:
                    return joblib.load(model_file)

    raise FileNotFoundError(
        f"Modelo '{model_filename}' não encontrado na raiz nem em '{zip_path.name}'."
    )


def load_uploaded_dataframe(uploaded_file) -> pd.DataFrame:
    """Lê arquivos CSV (vírgula ou ponto-e-vírgula) e Excel (.xls/.xlsx)."""
    suffix = Path(uploaded_file.name).suffix.lower()

    if suffix in {".xls", ".xlsx"}:
        try:
            uploaded_file.seek(0)
            df = pd.read_excel(uploaded_file)
            df.columns = df.columns.astype(str).str.strip()
            return df
        except Exception:
            # Alguns arquivos .xls deste dataset são CSVs separados por ';'
            uploaded_file.seek(0)

    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = df.columns.astype(str).str.strip()
    return df


st.set_page_config(page_title="ArquiteturAI — Validador de Modelos", layout="wide")
st.title("📊 ArquiteturAI — Validador de Modelos UDI")
st.caption(
    "Avaliação interativa de modelos de Machine Learning (Decision Tree e Random Forest) "
    "para predição de iluminação natural (Useful Daylight Illuminance — UDI)."
)

# === 1. Upload do arquivo ===
arquivo = st.file_uploader(
    "📁 Faça upload do arquivo de validação (CSV, XLS ou XLSX)",
    type=["csv", "xls", "xlsx"],
)

if arquivo is not None:
    try:
        df_val = load_uploaded_dataframe(arquivo)
        st.success(f"✅ Arquivo '{arquivo.name}' carregado ({len(df_val)} linhas).")

        st.write("📋 Pré-visualização dos dados:")
        st.dataframe(df_val.head(), use_container_width=True)

        # === 2. Escolha do modelo e target ===
        col_m, col_t = st.columns(2)
        with col_m:
            modelo_opcao = st.selectbox(
                "🔍 Escolha o tipo de modelo:",
                ("Decision Tree", "Random Forest"),
            )
        with col_t:
            target_opcao = st.selectbox(
                "🎯 Escolha o target (coluna alvo):",
                ("UDI", "UDI_more", "UDI_less"),
            )

        prefixo = (
            "best_random_forest_model"
            if modelo_opcao == "Random Forest"
            else "best_decision_tree_model"
        )
        modelo_filename = (
            f"{prefixo}.pkl"
            if target_opcao == "UDI"
            else f"{prefixo}_{target_opcao}.pkl"
        )

        if target_opcao not in df_val.columns:
            st.error(
                f"❌ A coluna '{target_opcao}' não foi encontrada no arquivo. "
                f"Colunas disponíveis: {', '.join(df_val.columns)}"
            )
        else:
            df_clean = df_val.dropna(subset=[target_opcao]).copy()
            dropped_na = len(df_val) - len(df_clean)
            if dropped_na > 0:
                st.warning(
                    f"⚠️ {dropped_na} linha(s) com valores ausentes em '{target_opcao}' foram ignoradas."
                )

            X_val = df_clean.drop(columns=ALL_TARGETS, errors="ignore")
            y_val = df_clean[target_opcao]

            try:
                modelo = load_model(modelo_filename)
            except FileNotFoundError as exc:
                st.error(f"❌ {exc}")
            else:
                if hasattr(modelo, "feature_names_in_"):
                    expected_cols = [str(c).strip() for c in modelo.feature_names_in_]
                    missing = [c for c in expected_cols if c not in X_val.columns]
                    if missing:
                        st.error(
                            f"❌ Faltam colunas esperadas pelo modelo: {', '.join(missing)}"
                        )
                        st.stop()
                    X_val = X_val[expected_cols]

                y_pred = modelo.predict(X_val)
                r2 = r2_score(y_val, y_pred)
                mae = mean_absolute_error(y_val, y_pred)
                rmse = float(np.sqrt(mean_squared_error(y_val, y_pred)))

                st.subheader("📈 Resultado da Validação")
                c1, c2, c3 = st.columns(3)
                c1.metric("R² Score", f"{r2:.4f}")
                c2.metric("MAE", f"{mae:.4f}")
                c3.metric("RMSE", f"{rmse:.4f}")

                df_resultado = X_val.copy()
                df_resultado["Real"] = y_val.values
                df_resultado["Previsto"] = y_pred
                df_resultado["Erro Absoluto"] = np.abs(y_val.values - y_pred)

                st.subheader("📊 Comparativo Real vs Previsto")
                st.dataframe(df_resultado, use_container_width=True)

                st.subheader("📉 Gráfico de Dispersão (Real vs Previsto)")
                fig = px.scatter(
                    df_resultado,
                    x="Real",
                    y="Previsto",
                    title=f"Dispersão: Valor Real vs Previsto ({modelo_opcao} — {target_opcao})",
                    labels={"Real": "Valor Real", "Previsto": "Valor Previsto"},
                    opacity=0.7,
                )
                min_v = float(min(df_resultado["Real"].min(), df_resultado["Previsto"].min()))
                max_v = float(max(df_resultado["Real"].max(), df_resultado["Previsto"].max()))
                fig.add_shape(
                    type="line",
                    x0=min_v,
                    y0=min_v,
                    x1=max_v,
                    y1=max_v,
                    line=dict(color="red", dash="dash"),
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)

                csv_resultado = df_resultado.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Baixar comparativo em CSV",
                    csv_resultado,
                    f"resultado_{modelo_opcao.lower().replace(' ', '_')}_{target_opcao}.csv",
                    "text/csv",
                )

    except Exception as e:
        st.error(f"⚠️ Erro ao processar o arquivo: {e}")
