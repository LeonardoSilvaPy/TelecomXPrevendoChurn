import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ======================
# 1) Carregar dados tratados
# ======================
# Substitua pelo caminho do CSV tratado anteriormente
df = pd.read_csv("telecomx_tratado.csv")

# ======================
# 2) Pré-processamento
# ======================
# Converter colunas categóricas em numéricas
cat_cols = df.select_dtypes(include=["object"]).columns
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

# Separar features e target
target = "churn"
X = df.drop(columns=[target])
y = df[target]

# Normalização (para modelos sensíveis à escala)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ======================
# 3) Análise de correlação
# ======================
corr_matrix = df.corr()
plt.figure(figsize=(12,10))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Matriz de Correlação")
plt.show()

# Seleciona variáveis com correlação significativa com o target
corr_target = corr_matrix[target].abs().sort_values(ascending=False)
print("\nCorrelações com churn:")
print(corr_target)

# ======================
# 4) Divisão treino/teste
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

# ======================
# 5) Treinamento dos modelos
# ======================
# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# ======================
# 6) Avaliação dos modelos
# ======================
def avaliar_modelo(nome, y_true, y_pred):
    print(f"\n=== {nome} ===")
    print("Acurácia:", accuracy_score(y_true, y_pred))
    print("F1-score:", f1_score(y_true, y_pred))
    print("\nRelatório de classificação:")
    print(classification_report(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Matriz de Confusão - {nome}")
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.show()

avaliar_modelo("Random Forest", y_test, y_pred_rf)
avaliar_modelo("Logistic Regression", y_test, y_pred_lr)

# ======================
# 7) Importância das variáveis (Random Forest)
# ======================
feat_importances = pd.Series(rf.feature_importances_, index=X.columns)
feat_importances.sort_values(ascending=False).plot(kind="bar", figsize=(12,5), title="Importância das Variáveis - RF")
plt.show()

# ======================
# 8) Conclusão estratégica
# ======================
top_features = feat_importances.sort_values(ascending=False).head(5)
print("\nPrincipais fatores que influenciam a evasão (top 5):")
for i, f in enumerate(top_features.index, 1):
    print(f"{i}. {f} (importância: {top_features[f]:.3f})")

print("""
Insights estratégicos:
- Clientes em contratos de curto prazo ou com menor fidelidade têm maior risco de churn.
- Formas de pagamento e tipo de serviço (internet, TV, telefone) impactam significativamente.
- Clientes com histórico de menor gasto mensal e menor tempo de tenure são mais propensos a cancelar.
- Estratégias de retenção devem priorizar esses segmentos de alto risco, oferecendo incentivos e planos de fidelização.
""")

