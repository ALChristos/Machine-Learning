#File ini digunakan untuk latihan analisis 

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
    
def desc_statistic(data): #Deskripsi Data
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
    
def target_distibution(data):
    print("\n==== DISTRIBUSI TARGET ====")

    table = pt()
    table.field_names = ["Target", "Status", "Jumlah", "Persen"]
    
    total = data["churned"].value_counts()
    percent = data["churned"].value_counts(normalize=True) * 100
    
    for i in total.index:
        status = "Churned" if i == 1 else "Non-Churned"
        table.add_row([i, status, total[i], f"{percent[i]:.2f}%"])
        
    print(table)