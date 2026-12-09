import pandas as pd

# Membaca dataset
df = pd.read_csv("customer_churn.csv")

# Melihat 5 data pertama
print(df.head())

print("\nInformasi Dataset:")
print(df.info())

print("\nStatistik Dataset:")
print(df.describe())

print("\nCorrelation")
print(df[["age", "monthly_bill", "churn"]].corr())

import matplotlib.pyplot as plt

plt.hist(df["age"], bins=10, edgecolor="black")

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
print(df["age"].value_counts().sort_index())

plt.show()