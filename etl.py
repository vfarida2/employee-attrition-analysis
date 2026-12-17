import pandas as pd
import numpy as np

# ========== 1. EXTRACT (oxu) ==========
df = pd.read_csv("data/employee_analytics_dirty_dataset.csv")
print("Xam data:", df.shape)

# ========== 2. CLEANING (temizle) ==========

# --- 2.1 Metn sutunlari: bosluqlari sil, standart yaz ---
for col in ["Employee_ID", "Department", "Gender", "Attrition"]:
    df[col] = df[col].str.strip()          # " SALES " -> "SALES"
    df[col] = df[col].replace("", np.nan)  # bos setir -> NaN

df["Department"] = df["Department"].str.upper().replace({
    "SALES": "Sales",
    "FINANCE": "Finance",
    "MARKETING": "Marketing",
    "OPERATIONS": "Operations",
    "CUSTOMER SUPPORT": "Customer Support",
    # IT ve HR oldugu kimi qalir
})
df["Gender"] = df["Gender"].str.capitalize()   # "female" -> "Female"

# --- 2.2 Dublikatlari sil ---
df = df.drop_duplicates()                           # tam eyni setirler
df = df.drop_duplicates(subset="Employee_ID")       # eyni ID (ilkini saxla)

# --- 2.3 Yanlis deyerleri NaN et ---
df.loc[(df["Age"] < 18) | (df["Age"] > 65), "Age"] = np.nan
df.loc[(df["Salary_AZN"] < 100) | (df["Salary_AZN"] > 20000), "Salary_AZN"] = np.nan
df.loc[(df["Experience_Years"] < 0) | (df["Experience_Years"] > 45), "Experience_Years"] = np.nan
df.loc[~df["Job_Satisfaction"].between(1, 5), "Job_Satisfaction"] = np.nan
df.loc[~df["Performance_Rating"].between(1, 5), "Performance_Rating"] = np.nan

# Tecrube yasdan boyuk ola bilmez (16 yasdan işləyir deyək)
df.loc[df["Experience_Years"] > df["Age"] - 16, "Experience_Years"] = np.nan

# --- 2.4 Bos deyerleri doldur ---
df["Department"] = df["Department"].fillna("Unknown")
df["Gender"] = df["Gender"].fillna("Unknown")

num_cols = ["Age", "Salary_AZN", "Experience_Years", "Job_Satisfaction", "Performance_Rating"]
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())     # median ile doldur

# Tam ede cevir
for col in ["Age", "Experience_Years", "Job_Satisfaction", "Performance_Rating"]:
    df[col] = df[col].round().astype(int)

# Attrition (hedef sutun) doldurulmur, bos qalir

# ========== 3. FEATURE ENGINEERING (yeni sutunlar) ==========
df["Attrition_Flag"] = df["Attrition"].map({"Yes": 1, "No": 0})

df["Age_Group"] = pd.cut(df["Age"], bins=[17, 25, 35, 45, 65],
                         labels=["18-25", "26-35", "36-45", "46-65"])

df["Salary_Band"] = pd.qcut(df["Salary_AZN"], q=4,
                            labels=["Low", "Mid-Low", "Mid-High", "High"])

df["Is_High_Performer"] = (df["Performance_Rating"] >= 4).astype(int)

# ========== 4. YOXLAMA ==========
print("Temiz data:", df.shape)
print("Qalan bos deyerler:\n", df.isna().sum())
print("ID unikaldir:", df["Employee_ID"].is_unique)

# ========== 5. LOAD (saxla) ==========
df.to_csv("data/employee_clean.csv", index=False)

# ========== 6. SADE ANALIZ ==========
print("\nDepartament uzre orta maas:")
print(df.groupby("Department")["Salary_AZN"].mean().round(2))

print("\nDepartament uzre attrition faizi:")
print(df.groupby("Department")["Attrition_Flag"].mean().round(3))
