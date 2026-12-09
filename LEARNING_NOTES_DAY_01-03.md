# Hybrid AI Engineer — Learning Documentation
## Day 1–Day 3: Python, Data Processing & Exploratory Data Analysis

**Periode:** 8–9 Desember 2026  
**Project:** Customer Churn Prediction  
**Environment:** Python 3.14.10  
**Libraries:** NumPy, Pandas, Matplotlib, Scikit-learn  
**Learning Approach:** Hands-on Learning

---

# Day 1 — Python, NumPy & Pandas Fundamentals

**Tanggal:** 8 Desember 2026

## 1. Learning Objectives

Memahami dasar pengolahan data menggunakan Python, NumPy, dan Pandas sebagai fondasi sebelum mempelajari Machine Learning.

## 2. Python List vs NumPy Array

Python List digunakan untuk menyimpan sekumpulan nilai, sedangkan NumPy Array dirancang untuk operasi numerik yang efisien.

Contoh:

```python
import numpy as np

sales = [100, 150, 200]
numbers = np.array([100, 150, 200])

print(sales * 2)
print(numbers * 2)
```

Hasil:

```text
[100, 150, 200, 100, 150, 200]
[200 300 400]
```

Perbedaan:
- Python List mengulang elemen ketika dikalikan dengan integer.
- NumPy Array melakukan operasi perkalian terhadap setiap elemen.

Operasi NumPy yang dipelajari:

```python
sales = np.array([10, 20, 30, 40, 50])

print(sales + 10)
print(sales.mean())
print(sales.sum())
```

Hasil:
- Penambahan 10: `[20, 30, 40, 50, 60]`
- Mean: `30`
- Sum: `150`

## 3. Pandas DataFrame

Pandas digunakan untuk mengolah data berbentuk tabel yang memiliki baris dan kolom.

Contoh:

```python
import pandas as pd

data = {
    "customer": ["C001", "C002", "C003", "C004"],
    "age": [25, 30, 22, 35],
    "monthly_bill": [100000, 150000, 120000, 200000]
}

df = pd.DataFrame(data)

print(df)
```

Konsep yang dipelajari:
- DataFrame merupakan struktur data dua dimensi.
- Setiap kolom dapat memiliki tipe data berbeda.
- DataFrame cocok untuk pengolahan dataset Machine Learning.

## 4. Data Filtering

Filtering digunakan untuk memilih baris berdasarkan kondisi tertentu.

Contoh:

```python
filtered = df[df["age"] > 25]

print(filtered)
```

Hasilnya menampilkan pelanggan dengan usia di atas 25 tahun.

Fungsi yang dipelajari:
- `df["age"]`: memilih kolom.
- `df[df["age"] > 25]`: memilih baris berdasarkan kondisi.
- `mean()`: menghitung rata-rata.
- `sum()`: menghitung total.
- `min()` dan `max()`: mencari nilai minimum dan maksimum.

## 5. Day 1 Summary

Materi yang telah dipelajari:
- Python List dan NumPy Array.
- Operasi numerik menggunakan NumPy.
- Pembuatan Pandas DataFrame.
- Statistik dasar.
- Boolean Filtering.

---

# Day 2 — Data Cleaning & Preprocessing

**Tanggal:** 9 Desember 2026

## 1. Learning Objectives

Memahami proses pembersihan dan persiapan dataset sebelum digunakan untuk training Machine Learning.

## 2. Membuat Dataset Customer Churn

Dataset latihan menggunakan lima pelanggan sintetis.

```python
import pandas as pd

data = {
    "customer": ["C001", "C002", "C003", "C004", "C005"],
    "age": [25, 30, None, 35, 28],
    "monthly_bill": [100000, None, 120000, 200000, 150000],
    "churn": [0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)
```

Keterangan:
- `customer`: ID pelanggan.
- `age`: usia pelanggan.
- `monthly_bill`: tagihan bulanan.
- `churn`: status pelanggan.
  - 0 = tidak churn.
  - 1 = churn.

Dataset sengaja memiliki missing values untuk latihan data cleaning.

## 3. Missing Values

Missing values merupakan nilai yang kosong atau tidak tersedia dalam dataset.

Mendeteksi missing values:

```python
print(df.isnull())
print(df.isnull().sum())
print(df.isnull().sum().sum())
```

Hasil:
- Kolom age: 1 missing value.
- Kolom monthly_bill: 1 missing value.
- Total: 2 missing values.

## 4. Menghapus Missing Values

Menggunakan `dropna()`:

```python
df_clean = df.dropna()
```

Fungsi ini menghapus baris yang memiliki nilai kosong.

Pada dataset latihan, hasilnya adalah tiga baris.

## 5. Mengisi Missing Values

Menggunakan `fillna()`:

```python
df["age"] = df["age"].fillna(df["age"].mean())

df["monthly_bill"] = df["monthly_bill"].fillna(
    df["monthly_bill"].mean()
)
```

Hasil:
- Missing value pada age diisi dengan 29.5.
- Missing value pada monthly_bill diisi dengan 142500.

Pemilihan mean, median, atau metode lainnya harus disesuaikan dengan karakteristik data.

Catatan: Pada workflow Machine Learning, nilai imputasi idealnya dipelajari dari training data saja untuk menghindari data leakage.

## 6. Menghapus Data Duplikat

Untuk menghapus baris duplikat digunakan:

```python
df = df.drop_duplicates()
```

Jika ingin memeriksa duplikasi berdasarkan ID pelanggan:

```python
df = df.drop_duplicates(subset=["customer"])
```

Perlu dipastikan bahwa record tersebut memang duplikat yang tidak valid. Satu pelanggan dapat memiliki beberapa transaksi yang sah.

Perbedaan:
- `dropna()`: menghapus data kosong.
- `drop_duplicates()`: menghapus data duplikat.

## 7. Features dan Target

Dalam Supervised Learning, dataset dibagi menjadi input dan target.

Contoh:

```python
X = df[["age", "monthly_bill"]]
y = df["churn"]
```

Keterangan:

**Features (X):**
- age
- monthly_bill

**Target (y):**
- churn

Target tidak boleh dimasukkan sebagai feature ketika target yang sama sedang diprediksi. Hal tersebut dapat menyebabkan target leakage.

## 8. Export dan Import CSV

Menyimpan dataset:

```python
df.to_csv("customer_churn.csv", index=False)
```

Membaca dataset:

```python
data = pd.read_csv("customer_churn.csv")

print(data.head())
```

Perbedaan variabel:
- `df`: DataFrame setelah proses fillna.
- `df_clean`: DataFrame hasil dropna sebelum fillna.
- `data`: DataFrame yang dibaca dari file CSV.

## 9. Day 2 Summary

Materi yang telah dipelajari:
- Missing values.
- `isnull()` dan `sum()`.
- `dropna()` dan `fillna()`.
- `drop_duplicates()`.
- Features dan target.
- Export dan import CSV.

---

# Day 3 — Exploratory Data Analysis (EDA)

**Tanggal:** 9 Desember 2026

## 1. Learning Objectives

Memahami karakteristik dataset menggunakan statistik deskriptif, korelasi, dan visualisasi.

EDA merupakan proses eksplorasi data sebelum melakukan training Machine Learning.

## 2. Membaca Dataset

```python
import pandas as pd

df = pd.read_csv("customer_churn.csv")

print(df.head())
```

Fungsi:
- `head()`: melihat lima baris pertama.
- `info()`: melihat informasi kolom dan tipe data.
- `describe()`: melihat statistik deskriptif.

## 3. Statistik Deskriptif

```python
print(df.info())
print(df.describe())
```

Istilah penting:

| Statistik | Keterangan |
|---|---|
| count | Jumlah data |
| mean | Rata-rata |
| std | Standar deviasi |
| min | Nilai minimum |
| 25% | Kuartil pertama |
| 50% | Median |
| 75% | Kuartil ketiga |
| max | Nilai maksimum |

Hasil dataset latihan:

| Kolom | Mean | Min | Max |
|---|---:|---:|---:|
| age | 29.5 | 25 | 35 |
| monthly_bill | 142500 | 100000 | 200000 |
| churn | 0.4 | 0 | 1 |

## 4. Correlation Analysis

Korelasi digunakan untuk melihat hubungan linear antara dua variabel numerik.

```python
print(df[["age", "monthly_bill", "churn"]].corr())
```

Hasil latihan:

| Pasangan | Korelasi |
|---|---:|
| age – monthly_bill | 0.904856 |
| age – churn | 0.752355 |
| monthly_bill – churn | 0.696778 |

Interpretasi umum:

- Mendekati +1: hubungan linear positif kuat.
- Mendekati 0: hubungan linear lemah.
- Mendekati -1: hubungan linear negatif kuat.

Catatan penting:
- Korelasi tidak membuktikan sebab-akibat.
- Korelasi mendekati nol tidak otomatis berarti feature tidak berguna.
- Hubungan non-linear mungkin tidak tertangkap oleh korelasi Pearson.
- Hasil korelasi dari lima pelanggan belum cukup untuk kesimpulan yang dapat digeneralisasi.

## 5. Data Visualization dengan Matplotlib

Membuat histogram:

```python
import matplotlib.pyplot as plt

plt.hist(df["age"], bins=5, edgecolor="black")

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")

plt.show()
```

Histogram digunakan untuk melihat distribusi data numerik.

Konsep `bins`:
- `bins=5`: membagi rentang data menjadi lima kelompok.
- `bins=10`: membagi rentang data menjadi sepuluh kelompok.

Jumlah bins memengaruhi detail visualisasi, tetapi tidak mengubah dataset.

## 6. Memahami Distribusi Data

Contoh distribusi pelanggan:

| Rentang usia | Jumlah |
|---|---:|
| 20–30 | 100 |
| 31–40 | 500 |
| 41–50 | 2000 |
| 51–60 | 7400 |

Distribusi tersebut tidak merata.

Namun, feature yang distribusinya tidak merata tidak otomatis harus diseimbangkan.

Kita perlu mempertimbangkan apakah distribusi tersebut memang menggambarkan populasi pelanggan sebenarnya.

## 7. Class Imbalance

Contoh distribusi target:

| Churn | Jumlah |
|---|---:|
| 0 — Tidak churn | 9000 |
| 1 — Churn | 1000 |

Kondisi ini disebut class imbalance.

Jika model selalu memprediksi tidak churn, model bisa memperoleh accuracy 90%, tetapi gagal mendeteksi seluruh pelanggan churn.

Solusi yang dapat dipertimbangkan:
- Undersampling.
- Oversampling.
- Class weighting.

Teknik sampling harus diterapkan pada training data, bukan sebelum pembagian training dan testing, agar tidak terjadi data leakage.

## 8. Evaluasi Model

Metrik evaluasi yang diperkenalkan:

| Metric | Fungsi |
|---|---|
| Accuracy | Persentase prediksi yang benar |
| Precision | Ketepatan prediksi kelas positif |
| Recall | Kemampuan menemukan seluruh kelas positif |
| F1-Score | Keseimbangan Precision dan Recall |

Untuk customer churn, Recall penting diperhatikan karena kita ingin menemukan sebanyak mungkin pelanggan yang berpotensi churn.

## 9. Day 3 Summary

Materi yang telah dipelajari:
- Exploratory Data Analysis.
- `head()`, `info()`, dan `describe()`.
- Statistik deskriptif.
- Correlation analysis.
- Histogram menggunakan Matplotlib.
- Distribusi data.
- Class imbalance.
- Accuracy, Precision, Recall, dan F1-Score.

---

# Overall Learning Progress

| Day | Materi | Status |
|---|---|---|
| Day 1 | Python, NumPy, Pandas | Completed |
| Day 2 | Data Cleaning & Preprocessing | Completed |
| Day 3 | Exploratory Data Analysis | Completed |
| Day 4 | Machine Learning Fundamentals | Next |

## Development Environment

Project directory:

```text
hybrid-ai-customer-churn/
├── .venv/
├── day2_missing_values.py
├── day3_eda.py
└── customer_churn.csv
```

Libraries:
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Joblib

## Next Learning Milestone — Day 4

Materi selanjutnya:
1. Supervised Learning dan Unsupervised Learning.
2. Classification dan Regression.
3. Training dataset dan Testing dataset.
4. Train-test split menggunakan Scikit-learn.
5. Membuat model Logistic Regression pertama.

**Learning Goal:** Membangun pemahaman dari pengolahan data hingga model Machine Learning pertama untuk prediksi customer churn.

---

**Note:** Dataset customer churn yang digunakan dalam pembelajaran ini merupakan dataset sintetis untuk latihan. Dataset tidak merepresentasikan pelanggan atau transaksi perusahaan mana pun.