# -*- coding: utf-8 -*-
"""
SmartSign - aplicação web
Inteligência Computacional 26/27 - LEI - ISEC
David Pancas e Martim Alves
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from tensorflow import keras

PASTA = Path(__file__).parent

st.set_page_config(page_title="SmartSign", page_icon="🚦", layout="centered")


@st.cache_resource          # carrega o modelo só uma vez (e não a cada imagem)
def carregar_modelo():
    with open(PASTA / "classes.json", encoding="utf-8") as f:
        info = json.load(f)
    modelo = keras.models.load_model(PASTA / info["modelo"], compile=False)
    return modelo, info


modelo, info = carregar_modelo()
IMG_SIZE = info["img_size"]
NOMES = info["nomes_classes"]


def preparar(img, recorte, desl_x=0.0, desl_y=0.0):
    """Mesmo pré-processamento do treino: RGB, redimensionar (bilinear) para
    IMG_SIZE x IMG_SIZE, valores 0-255 (a normalização está dentro do modelo).
    'recorte' < 1 recorta um quadrado (o modelo foi treinado com imagens
    recortadas à volta do sinal); desl_x/desl_y (-1 a 1) movem esse quadrado."""
    img = ImageOps.exif_transpose(img).convert("RGB")      # corrige a rotação das fotos do telemóvel
    caixa = None
    if recorte < 1.0:
        w, h = img.size
        lado = int(min(w, h) * recorte)
        folga_x, folga_y = (w - lado) / 2, (h - lado) / 2  # quanto o quadrado pode andar para cada lado
        esq = int(folga_x * (1 + desl_x))                  # -1 -> encostado à esquerda, 1 -> à direita
        topo = int(folga_y * (1 + desl_y))                 # -1 -> em cima, 1 -> em baixo
        caixa = (esq, topo, esq + lado, topo + lado)
    entrada = img.crop(caixa) if caixa else img
    x = np.asarray(entrada.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32)
    return img, entrada, caixa, x[np.newaxis]              # x: (1, 96, 96, 3)


# ---------------- Interface ----------------
st.title("🚦 SmartSign")
st.caption("Classificação de sinais de trânsito com transfer learning (MobileNetV2, GTSRB) · "
           "Inteligência Computacional 26/27 · ISEC")

with st.sidebar:
    st.header("Opções")
    recorte = st.slider("Recorte central (zoom)", 0.3, 1.0, 1.0, 0.05,
                        help="O modelo foi treinado com imagens recortadas à volta do sinal. "
                             "Se o sinal estiver pequeno na foto, diminua para aproximar.")
    desl_x = st.slider("Mover na horizontal", -1.0, 1.0, 0.0, 0.05, disabled=recorte >= 1.0,
                       help="-1 = esquerda, 0 = centro, 1 = direita (só com recorte < 1)")
    desl_y = st.slider("Mover na vertical", -1.0, 1.0, 0.0, 0.05, disabled=recorte >= 1.0,
                       help="-1 = cima, 0 = centro, 1 = baixo (só com recorte < 1)")
    top_k = st.slider("Nº de classes a mostrar", 3, 10, 5)
    st.info("Para melhores resultados, fotografe o sinal de perto, centrado e a ocupar "
            "a maior parte da imagem.")
    st.caption(f"Modelo: {info['base']} · entrada {IMG_SIZE}×{IMG_SIZE} · {len(NOMES)} classes")

origem = st.radio("Origem da imagem", ["Carregar ficheiro(s)", "Câmara"], horizontal=True)

imagens = []
if origem == "Carregar ficheiro(s)":
    ficheiros = st.file_uploader("Escolha uma ou várias imagens (JPG/PNG)",
                                 type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    imagens = [(f.name, Image.open(f)) for f in ficheiros or []]
else:
    foto = st.camera_input("Tirar fotografia ao sinal")
    if foto is not None:
        imagens = [("Fotografia da câmara", Image.open(foto))]

if not imagens:
    st.write("Carregue uma imagem ou tire uma fotografia para obter a classificação.")

for nome, img in imagens:
    st.divider()
    original, entrada, caixa, x = preparar(img, recorte, desl_x, desl_y)
    probs = modelo.predict(x, verbose=0)[0]
    ordem = np.argsort(probs)[::-1][:top_k]
    classe = int(ordem[0])
    confianca = float(probs[classe])

    col_img, col_res = st.columns([1, 1.5])
    with col_img:
        if caixa:
            marcada = original.copy()
            ImageDraw.Draw(marcada).rectangle(caixa, outline=(255, 0, 0),
                                              width=max(2, original.width // 100))
            st.image(marcada, caption=f"{nome} (zona analisada a vermelho)", width=260)
            st.image(entrada, caption="O que o modelo vê", width=130)
        else:
            st.image(original, caption=nome, width=260)
    with col_res:
        st.subheader(f"{NOMES[classe]}")
        st.metric("Confiança", f"{confianca:.1%}", help=f"ClassId {classe}")
        if confianca < 0.5:
            st.warning("Confiança baixa: o sinal pode não pertencer às 43 classes do GTSRB "
                       "ou a imagem não está bem enquadrada.")
        tabela = pd.DataFrame({"Classe": [f"{i} · {NOMES[i]}" for i in ordem],
                               "Probabilidade": probs[ordem] * 100})
        st.dataframe(tabela, hide_index=True, use_container_width=True,
                     column_config={"Probabilidade": st.column_config.ProgressColumn(
                         "Probabilidade", format="%.1f%%", min_value=0, max_value=100)})
