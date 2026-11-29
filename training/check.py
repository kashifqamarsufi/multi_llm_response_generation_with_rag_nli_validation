import pandas as pd

df = pd.read_csv("datasets/training_dataset.csv")
print(df["accepted"].value_counts())