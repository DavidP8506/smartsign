# SmartSign — Meta III (Transferência de Aprendizagem e Deployment)
Inteligência Computacional 2026/27 · LEI · ISEC
David Pancas (2024136226) e Martim Alves (2024129824)

## Aplicação web
**https://smartsign-ic.streamlit.app**

Carregar uma ou várias imagens (ou usar a câmara) → a app mostra a classe prevista,
a confiança e as probabilidades das classes mais prováveis. Os controlos "Recorte",
"Mover na horizontal" e "Mover na vertical" permitem enquadrar o sinal (a zona
analisada aparece a vermelho), porque o modelo foi treinado com imagens recortadas
à volta do sinal.

## Conteúdo
| Pasta/ficheiro | Descrição |
|---|---|
| `codigo/smartsign_meta3.py` | Script completo: dados, balanceamento, extração de features, pesquisa (PSO, GWO, Random Search), tamanho do treino, treino final, teste, dataset próprio e Excel |
| `codigo/app/` | Aplicação Streamlit + modelo final (`modelo_final.keras`) + mapeamento de classes (`classes.json`) |
| `resultados/resultados_meta3.xlsx` | Todos os resultados (pesquisa, tamanho do treino, teste, por classe, dataset próprio) |
| `resultados/*.png` | Gráficos usados no relatório |

## Modelo final
MobileNetV2 (pré-treinada no ImageNet, entrada 96×96) + rede densa de topo
(352 unidades ReLU, dropout 0,2), com fine-tuning de toda a base.
Teste GTSRB (12 630 imagens): accuracy 97,4% · F1-macro 0,962.

## Como executar
**App localmente**
    cd codigo/app
    pip install -r requirements.txt
    streamlit run app.py

**Script** (requer o dataset GTSRB do Kaggle em `GTSRB/` e o dataset próprio em `Proprio/`, ao lado do script)
    pip install tensorflow==2.22.0-rc0 scikit-learn pandas matplotlib pillow openpyxl SwarmPackagePy
    python smartsign_meta3.py
- Se `pip install SwarmPackagePy` falhar: `pip install SwarmPackagePy --no-build-isolation`
- `MODO_RAPIDO = True` (secção 0) corre tudo em poucos minutos para testar o código.
- A execução completa é demorada (sobretudo o treino final). Os resultados ficam em `resultados_meta3/`.
