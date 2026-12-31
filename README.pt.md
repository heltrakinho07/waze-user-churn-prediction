# Previsão de abandono de utilizadores — Waze

[English](README.md) | **Português**

Portfólio independente de aprendizagem com assistência de IA, utilizando a amostra sintética fornecida pelo estudante. A análise estima a associação entre características de utilização e abandono mensal por regressão logística binária.

## Dados e resultados

- 14.999 utilizadores; 13 colunas incluindo o ID; 700 rótulos ausentes.
- 14.299 utilizadores rotulados; 17,74% churn.
- Treino: 9.151; validação: 2.288; teste: 2.860.
- Desenvolvimento com transformação logarítmica, engenharia de variáveis, redução de colinearidade, imputação e padronização ajustadas apenas no treino.

| Métrica | Limiar 0,50 | Limiar seleccionado 0,240 |
|---|---:|---:|
| Accuracy | 82,24% | 72,59% |
| Balanced accuracy | 52,76% | 65,85% |
| Precision — Churn | 49,32% | 33,49% |
| Recall — Churn | 7,10% | 55,42% |
| F1 — Churn | 0,124 | 0,418 |
| ROC-AUC | 0,740 | 0,740 |

O modelo identifica 281 dos 507 casos de churn no teste, com 558 falsos positivos. O número de dias de condução e o tempo desde o registo apresentam associações ajustadas negativas com o churn.

![Matriz de confusão](visualizations/confusion_matrix.svg)

- [Notebook Jupyter](notebooks/01_logistic_regression.ipynb)
- [Código Python](src/churn_analysis.py)
- [Estratégia PACE PT](reports/pace_strategy.pt.md) · [EN](reports/pace_strategy.en.md)
- [Resumo executivo PT](reports/executive_summary.pt.md) · [EN](reports/executive_summary.en.md)
- [Resultados JSON](results/summary.json)
- [Visualizações](visualizations/README.md)
- [Dados e dicionário](data/README.md)

## Execução

Colocar o CSV autorizado em `data/waze_dataset.csv`, instalar as dependências com `pip install -r requirements.txt` e executar `python src/churn_analysis.py data/waze_dataset.csv` ou abrir o notebook.

## Limitações

As variáveis mensais e a ocorrência de churn referem-se ao mesmo período; o modelo não demonstra previsão prospectiva do mês seguinte. Os dados são sintéticos e existem inconsistências entre dias de condução nulos e distâncias positivas. A avaliação pressupõe observações únicas, mas não consegue verificar dependência entre utilizadores. Validar temporalmente, calibrar as probabilidades e testar o impacto e custos das campanhas antes de utilização operacional.

O dataset e os materiais oficiais do Coursera não são redistribuídos.
