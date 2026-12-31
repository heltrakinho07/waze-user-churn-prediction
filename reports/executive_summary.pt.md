# Resumo executivo — Churn mensal de utilizadores

**Objectivo.** Explorar características de utilização associadas ao abandono mensal e avaliar a regressão logística binária na amostra sintética.

**Metodologia.** Dos 14.999 utilizadores, 14.299 têm rótulo conhecido (17,74% churn). O modelo utiliza dias de condução, antiguidade, distância, duração, sessões e contagens históricas de navegação, distância por dia de condução e dispositivo. Foram eliminados preditores redundantes e aplicadas transformações ajustadas apenas no treino. A validação seleccionou o modelo não ponderado com limiar 0,240.

| Métrica (2.860 utilizadores de teste) | Resultado |
|---|---:|
| ROC-AUC | 0,740 |
| Average precision | 0,367 |
| Accuracy / Balanced accuracy | 72,59% / 65,85% |
| Precision / Recall de churn | 33,49% / 55,42% |
| F1 de churn | 0,418 |

O modelo identifica 281 dos 507 casos de churn, com 558 falsos positivos. No limiar padrão, identifica apenas 36 casos. A referência que prevê sempre retenção atinge 82,27% accuracy, mas não identifica nenhum churn. A frequência de condução e antiguidade têm associações ajustadas negativas com abandono.

**Impacto.** O ajuste do limiar permite detectar mais casos de risco, mas exige avaliar o custo de contactar utilizadores que não abandonariam a aplicação.

**Recomendação.** Recolher informação anterior ao período de churn, validar temporalmente, calibrar probabilidades e testar intervenções de retenção com consentimento. Dados sintéticos e janelas sobrepostas impedem concluir que existe capacidade de previsão prospectiva ou efeito causal. O modelo não está preparado para produção.
