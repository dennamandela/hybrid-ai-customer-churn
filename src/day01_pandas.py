import pandas as pd

data = {
    "customer": ["C001", "C002", "C003", "C004"],
    "age": [25, 30, 22, 35],
    "monthly_bill": [100000, 150000, 120000, 200000]
}

df = pd.DataFrame(data)

print (df)
print("\nRata-rata tagihan:")
print(df["monthly_bill"].mean())

print("\nRata-rata umur:")
print(df["age"].mean())

print("\nTotal tagihan:")
print(df["monthly_bill"].sum())

print("\nMaksimal tagihan:")
print(df["monthly_bill"].max())

print("\nMinimal tagihan:")
print(df["monthly_bill"].min())

filtered = df[df["age"] < 25]
print(filtered)