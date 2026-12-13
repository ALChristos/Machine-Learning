from prettytable import PrettyTable as pt
from pathlib import Path
import pandas as pd
import joblib
import math

def pilih_kategori(nama_fitur, pilihan):
    print(f"\n{nama_fitur}")

    for i, kategori in enumerate(pilihan, start=1):
        print(f"{i}. {kategori}")

    while True:
        try:
            nomor = int(input("Pilih nomor: "))

            if 1 <= nomor <= len(pilihan):
                return pilihan[nomor - 1]

            print("Pilihan tidak tersedia")

        except ValueError:
            print("Masukkan angka yang valid")
            
def input_pelanggan(model):
    print("\n==== INPUT DATA PELANGGAN ====")

    data = {
        "age": input_numerik("Usia pelanggan: ", int, 1, 120),
        "watch_hours": input_numerik("Total Durasi menonton (Jam): ", float),
        "last_login_days": input_numerik("Hari sejak login terakhir (Hari): ", int),
        "monthly_fee": input_numerik("Biaya langganan bulanan (USD): ", float),
        "number_of_profiles": input_numerik("Jumlah profil: ", int, 1),
        "avg_watch_time_per_day": input_numerik("Rata-rata durasi (Jam) menonton per hari: ", float, 0, 24)
    }

    encoder = model.named_steps["preprosessing"].named_transformers_["cat"]

    for fitur, kategori in zip(
        encoder.feature_names_in_,
        encoder.categories_
    ):
        data[fitur] = pilih_kategori(fitur, kategori)

    return pd.DataFrame([data], columns= model.feature_names_in_)

def tampilkan_data_pelanggan(data_pelanggan):
    print("\n==== DATA PELANGGAN ====")

    table = pt()
    table.field_names = ["Fitur", "Nilai"]
    table.align = "l"

    for fitur in data_pelanggan.columns:
        table.add_row([fitur, data_pelanggan[fitur].iloc[0]])

    print(table)

def prediksi_pelanggan(model, data_pelanggan):
    prediksi = model.predict(data_pelanggan)[0]
    probabilitas = model.predict_proba(data_pelanggan)[0]

    print("\n==== HASIL PREDIKSI ====")

    if prediksi == 1:
        print("Status: Churn")
        print("Pelanggan diprediksi berhenti berlangganan")
    else:
        print("Status: Non-Churn")
        print("Pelanggan diprediksi tetap berlangganan")

    print(f"Probabilitas Non-Churn: {probabilitas[0]:.2%}")
    print(f"Probabilitas Churn: {probabilitas[1]:.2%}")
    
def input_numerik(pesan, tipe, minimum=0, maksimum=None):
    while True:
        try:
            nilai = tipe(input(pesan))

            if not math.isfinite(nilai):
                print("Masukkan angka yang valid")
                continue

            if nilai < minimum:
                print(f"Nilai input minimal adalah {minimum}")
                continue

            if maksimum is not None and nilai > maksimum:
                print(f"Nilai maksimal adalah {maksimum}")
                continue

            return nilai

        except ValueError:
            print("Masukkan angka dengan format yang benar")

def main():
    base_directory = Path(__file__).resolve().parent
    model_path = base_directory / "Models" / "churn_model.joblib"

    model = joblib.load(model_path)

    print("==== Model Berhasil Dimuat ====")
    data_pelanggan = input_pelanggan(model)
    tampilkan_data_pelanggan(data_pelanggan)
    prediksi_pelanggan(model, data_pelanggan)

if __name__ == "__main__":
    main()