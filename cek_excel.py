import pandas as pd
df = pd.read_excel("dataset_evaluation/dataset_natural.xlsx")
print(df.columns.tolist())
for col in df.columns:
    print([col, repr(col), len(col)])
