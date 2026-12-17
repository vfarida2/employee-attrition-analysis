import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

# 1. Datani oxu (attrition bos olanlari cixar)
df = pd.read_csv("data/employee_clean.csv")
df = df.dropna(subset=["Attrition_Flag"])

# 2. X (girisler) ve y (hedef)
X = df[["Age", "Salary_AZN", "Experience_Years", "Job_Satisfaction", "Performance_Rating"]]
y = df["Attrition_Flag"]

# 3. Train / test bolgusu (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Reqemleri eyni olcuye getir
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Modeli oyret
model = LogisticRegression(class_weight="balanced")
model.fit(X_train, y_train)

# 6. Test et
pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

print("Hec ne etmeyen model (hamiya 'No' de):", round(1 - y_test.mean(), 3))
print("Modelin accuracy:", round(accuracy_score(y_test, pred), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, proba), 3))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

# 7. Hansi sutun ne qeder tesir edir
tesir = pd.Series(model.coef_[0], index=X.columns).sort_values()
print("\nSutunlarin tesiri (menfi = attrition azaldir):")
print(tesir.round(3))
