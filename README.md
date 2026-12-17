# Employee Attrition Analysis

İşçilərin işdən çıxma (attrition) analizi: data təmizləmə, EDA, ML modeli və interaktiv dashboard.

## Dataset
`data/employee_analytics_dirty_dataset.csv`: 2030 sətir, 9 sütun (sintetik dataset).
Problemlər: dublikatlar, yanlış yaş/maaş/təcrübə dəyərləri, boş dəyərlər, yazılış qarışıqlığı.
Təmizləmədən sonra 1988 sətir qalır.

## Layihə strukturu
```
data/        xam və təmiz dataset
src/         Python kodları
charts/      EDA qrafikləri
dashboard/   interaktiv HTML dashboard
```

## Addımlar
1. `src/etl.py`: təmizləmə (dublikat, yanlış dəyərlər, boş dəyərlər) və feature engineering
2. `src/charts.py`: 6 qrafik
3. `src/model.py`: Logistic Regression ilə attrition proqnozu
4. `dashboard/attrition_dashboard.html`: brauzerdə açılan dashboard (filtrlər, KPI, qrafiklər)

## Əsas nəticələr
- Ümumi attrition: 11.3%
- İş məmnuniyyəti 1–2 olanlarda attrition 23–24%, 3–5 olanlarda 8–9%
- Maaş, təcrübə, departament və performansın təsiri zəifdir
- Model: ROC-AUC ≈ 0.61 (5-qat cross-validation), recall 70%, precision 16%. Dataset sintetik olduğu üçün model zəifdir.

## İşlətmək
Layihənin kök qovluğundan:
```bash
pip install -r requirements.txt
python src/etl.py
python src/charts.py
python src/model.py
```
Sıra vacibdir: `etl.py` təmiz datanı yaradır, digər ikisi onu oxuyur.

## Qeyd
Kod və dashboard AI köməkçisi (Claude) ilə birgə hazırlanıb.
