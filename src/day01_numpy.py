import numpy as np

# Membuat data jumlah pelanggan
customers = np.array([100, 150, 200, 250, 300])

# Menghitung rata-rata
average = np.mean(customers)

# Menghitung total
total = np.sum(customers)

# Menghitung jumlah pelanggan baru
next_month = customers + 50

print("Data pelanggan:", customers)
print("Rata-rata:", average)
print("Total:", total)
print("Prediksi bulan depan:", next_month)