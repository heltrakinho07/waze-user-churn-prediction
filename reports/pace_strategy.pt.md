# Estratégia PACE — Estudo do churn Waze

Notas de estudo independentes, não constituindo uma submissão oficial do curso.

## Plan — Planeamento
- Partes interessadas fictícias: liderança de análise de dados, operações, produto e finanças/administração.
- Objectivo: estimar associações com churn mensal por regressão logística binária, dado que o resultado é retido/abandonou.
- A amostra possui 14.999 registos, 13 colunas (incluindo o identificador), 700 rótulos ausentes e 17,74% de churn nos 14.299 utilizadores rotulados. A sobreposição das janelas mensais impede afirmar capacidade prospectiva.
- Recursos: CSV sintético autorizado, Python, pandas, scikit-learn, NumPy, Matplotlib e Jupyter.

## Analyze — Análise
Auditar qualidade, valores ausentes, ID, distribuições, classes, correlações e valores extremos. Excluir os 700 casos sem rótulo do treino supervisionado e documentar essa exclusão. A razão distância/dia de condução é indefinida para dias iguais a zero, existindo 983 casos rotulados com zero dias e distância positiva; usar imputação ajustada exclusivamente no treino. Não confundir comportamento simulado com comportamento real. Proteger dados individuais, evitar inferências causais e utilizar avaliação equitativa.

## Construct — Construção
Dividir dados em treino (9.151), validação (2.288) e teste (2.860), estratificados. Excluir o ID, codificar dispositivo, aplicar log1p a variáveis assimétricas e criar distância por dia de condução. Reduzir colinearidade no treino: activity_days e drives foram excluídas por redundância com driving_days e sessions. O VIF máximo de variáveis numéricas é 4,63. Diagnósticos de logit observado por intervalos sugerem relação aproximadamente linear para dias e antiguidade, mas são fracos para sessões e algumas contagens históricas; não constituem teste formal ajustado. A independência para além do ID único não pode ser confirmada. Comparar regressão logística não ponderada e balanceada. Escolher no conjunto de validação o modelo não ponderado e limiar 0,240, maximizando F1; avaliar uma única vez no teste.

## Execute — Execução
ROC-AUC de 0,740, balanced accuracy de 65,85%, recall de 55,42%, precision de 33,49% e F1 de 0,418. O modelo detecta 281 de 507 abandonos, com 558 falsos positivos. A referência que prevê sempre retenção tem accuracy 82,27% e recall de churn zero. Dias de condução têm a associação ajustada negativa mais forte (odds ratio 0,424 por desvio-padrão de treino); antiguidade também é negativa (0,687). Os coeficientes mostram associação condicional, não causalidade.

Recomenda-se estudar padrões de diminuição da actividade prévia, calibrar probabilidades, definir custos de falsos positivos e negativos, realizar validação temporal com atributos disponíveis antes do resultado e testar intervenções com consentimento. Não usar a informação de dispositivo como critério de decisão adversa. Investigar desempenho por segmentos e monitorizar alterações dos dados.
