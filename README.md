📊 Projeto - Telecom X: Previsão de Churn (Machine Learning)

Este projeto é a segunda etapa do desafio Telecom X, onde avançamos da análise exploratória para modelos preditivos de churn.
O objetivo é prever quais clientes têm maior probabilidade de cancelar seus serviços e fornecer recomendações estratégicas para retenção.

🚀 Tecnologias Utilizadas

Python 3

Pandas → manipulação de dados

NumPy → operações numéricas

Scikit-learn → pré-processamento, modelos preditivos e métricas

Matplotlib / Seaborn → visualização de dados e gráficos

PdfPages (Matplotlib) → geração de relatório em PDF


🧰 Passos do Pipeline ML

Carregamento dos Dados

Importação do CSV previamente tratado.

Colunas categóricas padronizadas e convertidas para numéricas.

Pré-processamento

Label Encoding de colunas categóricas.

Normalização das variáveis numéricas.

Análise de Correlação

Identificação de variáveis mais correlacionadas com o churn.

Geração de heatmap de correlação.

Treinamento de Modelos

Random Forest Classifier

Logistic Regression

Divisão treino/teste com stratified split para balanceamento.

Avaliação dos Modelos

Métricas: acurácia e F1-score.

Matrizes de confusão para análise detalhada dos erros.

Importância das Variáveis

Ranking das variáveis mais influentes no churn (Random Forest).

Geração de Relatório em PDF

Contém sumário de métricas, matrizes de confusão, correlação, importância das variáveis e insights estratégicos.

📊 Insights e Recomendações Estratégicas

Clientes em contratos de curto prazo têm maior risco de churn.

Método de pagamento influencia significativamente a evasão (boleto eletrônico > débito automático/cartão).

Tipo de serviço contratado (internet, TV, telefone) impacta a probabilidade de cancelamento.

Clientes com baixo tempo de tenure e gasto mensal menor são mais propensos a cancelar.

Ações sugeridas:

Incentivar contratos mais longos com descontos ou benefícios.

Oferecer vantagens para clientes que migrem para métodos de pagamento mais estáveis.

Monitorar clientes recém-adquiridos e criar programas de fidelização nos primeiros meses.

Otimizar a qualidade dos serviços de maior impacto no churn (internet, TV, telefone).

💻 Como Executar

Instale as dependências:

pip install pandas numpy scikit-learn matplotlib seaborn


Execute o pipeline ML:

python telecomx_ml_churn.py


O script irá gerar:

Relatório em PDF (relatorio_ml_churn.pdf) com gráficos e recomendações.

Gráficos opcionais podem ser salvos em uma pasta imagens/ se você adaptar o código.

📝 Conclusão

Este projeto demonstra um pipeline completo de Machine Learning aplicado à previsão de churn, desde a preparação dos dados até a geração de um relatório estratégico.
As análises permitem à Telecom X identificar clientes de alto risco e agir preventivamente, reduzindo a evasão e aumentando a retenção.
Este projeto demonstra um pipeline completo de Machine Learning aplicado à previsão de churn, desde a preparação dos dados até a geração de um relatório estratégico.
As análises permitem à Telecom X identificar clientes de alto risco e agir preventivamente, reduzindo a evasão e aumentando a retenção.
