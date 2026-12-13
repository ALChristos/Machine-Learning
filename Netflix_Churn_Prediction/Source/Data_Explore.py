#File ini digunakan untuk latihan analisis data

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from prettytable import PrettyTable as pt

def load_data(file_path):
    data = pd.read_csv(file_path)
    return data

def dataset_view(data): #Overall View Data
    print("==== INFORMASI DATASET ====")
    table = pt()
    table.field_names = ["Informasi", "Jumlah"]
    
    table.add_row(["Banyak Baris", data.shape[0]])
    table.add_row(["Banyak Kolom", data.shape[1]])
    
    print(table)
        
    print("\n==== RINGKASAN DATASET ====")
    table = pt()
    table.field_names = ["No", "Nama Kolom", "Tipe Data", "Non-Null"]
    n = 1
    
    for i in data.columns:
        table.add_row([n, i, data[i].dtype, data[i].count()])
        n += 1
        
    print(table)
    
def display_tabel(data):
    table = pt()
    table.field_names = ["Index"] + data.columns.tolist()
    
    for i, row in data.iterrows():
        table.add_row([i] + row.tolist()) 
        
    print(table)
    
def des_statistik(data): #Deskripsi Data
    print("\n==== DESKRIPSI DATASET ====")
    display_tabel(data.describe().round(2))
    
def plot_distribution(data): #Test Grafik Distibusi Data Umur-Jumlah Pelanggan
    plt.figure(figsize= (10, 5))
    
    graf = sns.histplot(data= data, x = "age", bins= 20)
    
    for i in graf.containers:
        graf.bar_label(i, padding= 3, fontsize= 8)
        
    plt.title("Distribusi Usia Pelanggan")
    plt.xlabel("Usia")
    plt.ylabel("Jumlah Pelanggan")
    
    plt.show()
    
def target_distibution(data): #Mengecek ketimpangan kalsifikasi data
    print("\n==== DISTRIBUSI TARGET ====")
    table = pt()
    table.field_names = ["Target", "Status", "Jumlah", "Persen"]
    
    total = data["churned"].value_counts()
    percent = data["churned"].value_counts(normalize=True) * 100
    
    for i in total.index:
        status = "Churned" if i == 1 else "Non-Churned"
        table.add_row([i, status, total[i], f"{percent[i]:.2f}%"])
        
    print(table)
    
def missing_value(data): #Mengecek apakah ada data yang hilang dalam suatu kategori
    print("\n==== CEK MISSING VALUE DATASET ====")
    table = pt()
    table.field_names = ["Kolom", "Missing Value", "Persen"]
    
    missing = data.isna().sum()
    percent = (missing/data.shape[0]) * 100
    
    for i in missing.index:
        table.add_row([i, missing[i], f"{percent[i]:.2f}%"])
        
    print(table)
    
def data_duplikat(data): #Mengecek apakah ada data yang terduplikasi
    print("\n==== CEK DUPLIKASI DATA ====")
    table = pt()
    table.field_names = ["Jenis Data", "Jumlah Duplikat", "Persen"]
    
    id = data.duplicated(subset= "customer_id").sum()
    all_data = data.duplicated().sum()
    total = data.shape[0]
    
    table.add_row(["Seluruh Data", all_data, f"{(all_data/total) * 100:.2f}%"])
    table.add_row(["Data ID", id, f"{(id/total) * 100:.2f}%"])
    
    print(table)
    
def cek_outlier(data): #Mengecek data outlier
    print("\n==== CEK OUTLIER PADA DATA ====")
    table = pt()
    table.field_names = ["Kolom", "Q1", "Q3", "IQR", "Lower Bound", "Upper Bound", "Outlier"]
    
    kolom = [
        "age", 
        "watch_hours", 
        "last_login_days", 
        "monthly_fee", 
        "number_of_profiles", 
        "avg_watch_time_per_day"
        ]
    
    for i in kolom:
        q1 = data[i].quantile(0.25)
        q3 = data[i].quantile(0.75)
        iqr = q3 - q1
        lb = q1 - (1.5 * iqr)
        ub = q3 + (1.5 * iqr)
        
        outlier = ((data[i] < lb) | (data[i] > ub))
        table.add_row([i, round(q1, 2), round(q3, 2), round(iqr, 2), round(lb, 2), round(ub, 2), outlier.sum()])
        
    print(table)
    
def validasi_data(data): #Memvalidasi data agar tidak ada data anomali
    print("\n==== VALIDASI DATA ====")
    invalid = data["avg_watch_time_per_day"] > 24

    columns = [
        "age",
        "number_of_profiles",
        "avg_watch_time_per_day"
    ]

    print(f"Jumlah Data Invalid: {invalid.sum()}")

    display_tabel(data[invalid][columns])

    print(f"Min: {data['avg_watch_time_per_day'].min()}")
    print(f"Max: {data['avg_watch_time_per_day'].max()}")
    
def korelasi_data(data): 
    print("\n==== KORELASI FITUR DENGAN TARGET ====")
    table = pt()
    table.field_names = ["Kolom", "Korelasi dengan Churn"]
    
    correlation = data.corr(numeric_only= True)["churned"]
    
    for i in correlation.index:
        table.add_row([i, round(correlation[i], 3)])
        
    print(table)
    
def eksplorasi_data(data):
    dataset_view(data)
    des_statistik(data)
    plot_distribution(data)
    target_distibution(data)
    missing_value(data)
    data_duplikat(data)
    cek_outlier(data)
    validasi_data(data)