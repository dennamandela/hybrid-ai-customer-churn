import pandas as pd

data = {
    "customer": ["C001", "C002", "C003", "C004", "C005"],
    "age": [25, 30, None, 35, 28],
    "monthly_bill": [100000, None, 120000, 200000, 150000],
    "churn": [0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)
df_clean = df.dropna()
df["age"] = df["age"].fillna(df["age"].mean())
df["monthly_bill"] = df["monthly_bill"].fillna(
    df["monthly_bill"].mean()
)

X = df[["age", "monthly_bill"]]
y = df["churn"]

print("Features:")
print(X)

print("\nTarget:")
print(y)

print(df)
print(df.isnull())
print(df.isnull().sum())
print(df.isnull().sum().sum())
print(df_clean)
print(df["age"])

# Menyimpan dataset ke CSV
df.to_csv("customer_churn.csv", index=False)

# Membaca dataset dari CSV
data = pd.read_csv("customer_churn.csv")

# Menampilkan 5 baris pertama
print(data.head())

print("Jumlah baris df:", len(df))
print("Jumlah baris df_clean:", len(df_clean))
print("Jumlah baris data:", len(data))