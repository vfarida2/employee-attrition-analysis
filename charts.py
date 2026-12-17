import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/employee_clean.csv")
known = df.dropna(subset=["Attrition_Flag"])   # attrition bos olmayanlar

# 1. Departament uzre attrition faizi
known.groupby("Department")["Attrition_Flag"].mean().mul(100).sort_values().plot(kind="barh")
plt.title("Departament uzre attrition (%)")
plt.savefig("charts/chart1_attrition_departament.png")
plt.close()

# 2. Mamnuniyyet uzre attrition faizi
known.groupby("Job_Satisfaction")["Attrition_Flag"].mean().mul(100).plot(kind="bar")
plt.title("Is mamnuniyyeti uzre attrition (%)")
plt.savefig("charts/chart2_attrition_mamnuniyyet.png")
plt.close()

# 3. Departament uzre median maas
df.groupby("Department")["Salary_AZN"].median().sort_values().plot(kind="barh")
plt.title("Departament uzre median maas (AZN)")
plt.savefig("charts/chart3_maas_departament.png")
plt.close()

# 4. Tecrube ve maas
plt.scatter(df["Experience_Years"], df["Salary_AZN"], alpha=0.3)
plt.title("Tecrube ve maas")
plt.xlabel("Tecrube (il)")
plt.ylabel("Maas (AZN)")
plt.savefig("charts/chart4_tecrube_maas.png")
plt.close()

# 5. Maas qrupu uzre attrition faizi
known.groupby("Salary_Band")["Attrition_Flag"].mean().mul(100).plot(kind="bar")
plt.title("Maas qrupu uzre attrition (%)")
plt.savefig("charts/chart5_attrition_maas_qrupu.png")
plt.close()

# 6. Korrelyasiya
cols = ["Age", "Salary_AZN", "Experience_Years", "Job_Satisfaction", "Performance_Rating", "Attrition_Flag"]
plt.imshow(df[cols].corr(), cmap="coolwarm", vmin=-1, vmax=1)
plt.xticks(range(6), cols, rotation=45, ha="right")
plt.yticks(range(6), cols)
plt.colorbar()
plt.title("Korrelyasiya")
plt.tight_layout()
plt.savefig("charts/chart6_korrelyasiya.png")
plt.close()

print("6 qrafik yaradildi")
