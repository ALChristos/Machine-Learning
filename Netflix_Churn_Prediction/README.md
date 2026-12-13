
# Netflix Customer Churn Prediction

## 1. Deskripsi Proyek

Proyek ini merupakan implementasi Machine Learning menggunakan algoritma Decision Tree dan Random Forest untuk memprediksi customer churn pada layanan streaming Netflix menggunakan data sintetis.

Customer churn merupakan kondisi ketika pelanggan berhenti menggunakan atau berlangganan suatu layanan.

Penelitian ini menggunakan pendekatan Supervised Learning dengan metode Binary Classification, yaitu:

- 0: Non-Churn (pelanggan tetap berlangganan).
- 1: Churn (pelanggan berhenti berlangganan).

## 2. Tujuan Penelitian

- Menganalisis karakteristik dan pola perilaku pelanggan.
- Mengimplementasikan algoritma Decision Tree dan Random Forest.
- Membandingkan performa kedua algoritma.
- Melakukan optimasi hyperparameter menggunakan Grid Search.
- Menentukan model berdasarkan hasil evaluasi.
- Mengimplementasikan program prediksi pelanggan baru.

## 3. Dataset

Dataset diperoleh dari Kaggle:

[Netflix Customer Churn Dataset - Abdul Wadood](https://www.kaggle.com/datasets/abdulwadood11220/netflix-customer-churn-dataset)

| Keterangan | Jumlah |
|---|---:|
| Data awal | 5.000 |
| Jumlah kolom awal | 14 |
| Data setelah cleaning | 4.990 |
| Jumlah fitur prediksi | 12 |
| Jumlah kelas target | 2 |

Dataset yang digunakan merupakan data sintetis, bukan data pelanggan Netflix yang sebenarnya.

### Fitur Dataset

| Fitur | Keterangan |
|---|---|
| customer_id | Identitas pelanggan |
| age | Usia pelanggan |
| gender | Jenis kelamin |
| subscription_type | Jenis langganan |
| watch_hours | Total durasi menonton |
| last_login_days | Jumlah hari sejak login terakhir |
| region | Wilayah pelanggan |
| device | Perangkat yang digunakan |
| monthly_fee | Biaya langganan bulanan |
| payment_method | Metode pembayaran |
| number_of_profiles | Jumlah profil |
| avg_watch_time_per_day | Rata-rata durasi menonton per hari |
| favorite_genre | Genre favorit |
| churned | Target klasifikasi |

## 4. Teknologi dan Library

- Python 3.13.7
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- PrettyTable
- Joblib

Daftar lengkap dependency tersedia pada requirements.txt.

## 5. Metodologi Penelitian

### 5.1 Exploratory Data Analysis (EDA)

- Pemeriksaan struktur dataset.
- Analisis statistik deskriptif.
- Analisis distribusi data.
- Analisis distribusi target.
- Pemeriksaan missing value.
- Pemeriksaan data duplikat.
- Deteksi outlier menggunakan metode IQR.
- Pemeriksaan validitas data.
- Analisis korelasi fitur numerik terhadap target.

### 5.2 Data Preprocessing

- Menghapus 10 data dengan rata-rata durasi menonton harian yang berada di luar batas validasi.
- Menghapus customer_id dari fitur prediksi.
- Memisahkan fitur dan target.
- Melakukan One-Hot Encoding pada fitur kategorikal.
- Menggunakan ColumnTransformer dan Pipeline.
- Membagi dataset menggunakan Stratified Sampling.

Feature scaling tidak diterapkan karena algoritma berbasis pohon tidak bergantung pada skala fitur seperti algoritma berbasis jarak.

### 5.3 Data Splitting

| Dataset | Proporsi | Jumlah |
|---|---:|---:|
| Training | 70% | 3.493 |
| Validation | 15% | 748 |
| Testing | 15% | 749 |
| Total | 100% | 4.990 |

Data training digunakan untuk pelatihan dan hyperparameter tuning. Data validation digunakan untuk pemilihan model, sedangkan data testing digunakan untuk pengujian akhir.

### 5.4 Model Training

Algoritma yang digunakan:

**Decision Tree**

Algoritma klasifikasi yang membentuk struktur pohon berdasarkan aturan pemisahan fitur menggunakan Gini Impurity.

**Random Forest**

Algoritma ensemble yang menggabungkan beberapa Decision Tree dengan teknik bootstrap sampling dan pemilihan subset fitur secara acak.

### 5.5 Hyperparameter Tuning

Optimasi dilakukan menggunakan GridSearchCV dengan 3-Fold Cross-Validation dan F1-Score sebagai scoring metric.

| Hyperparameter | Kandidat |
|---|---|
| max_depth | 3, 5, 7, 10, None |
| min_samples_leaf | 1, 2, 5 |

Sebanyak 15 kombinasi hyperparameter diuji untuk masing-masing algoritma.

## 6. Hasil Penelitian

### 6.1 Hasil Hyperparameter Tuning

| Parameter | Decision Tree | Random Forest |
|---|---:|---:|
| Criterion | Gini | Gini |
| Max Depth | 10 | None |
| Min Samples Leaf | 1 | 1 |
| Random State | 1 | 1 |
| N Estimators | - | 100 |
| F1 Cross-Validation | 96,89% | 96,19% |

Hyperparameter tuning tidak menghasilkan peningkatan performa pada validation set dibandingkan konfigurasi awal.

### 6.2 Perbandingan Accuracy

| Dataset | Decision Tree | Random Forest |
|---|---:|---:|
| Training | 100% | 100% |
| Validation | 97,86% | 97,73% |
| Testing | 98,80% | 98,26% |

### 6.3 Hasil Pengujian Akhir

| Metrik | Decision Tree | Random Forest |
|---|---:|---:|
| Accuracy | 98,80% | 98,26% |
| Error Rate | 1,20% | 1,74% |
| Precision | 98,68% | 98,41% |
| Recall | 98,94% | 98,15% |
| F1-Score | 98,81% | 98,28% |

### 6.4 Confusion Matrix

**Decision Tree**

| Aktual / Prediksi | Non-Churn | Churn |
|---|---:|---:|
| Non-Churn | 366 | 5 |
| Churn | 4 | 374 |

**Random Forest**

| Aktual / Prediksi | Non-Churn | Churn |
|---|---:|---:|
| Non-Churn | 365 | 6 |
| Churn | 7 | 371 |

### 6.5 Model Terpilih

Decision Tree hasil hyperparameter tuning dipilih berdasarkan performa validation set.

Model tersebut menghasilkan testing accuracy sebesar 98,80% dan F1-Score sebesar 98,81%.

Model disimpan dalam bentuk Pipeline menggunakan Joblib sehingga dapat digunakan untuk prediksi tanpa melakukan training ulang.

## 7. Struktur Proyek

```text
Netflix_Churn_Prediction/
├── Data_Set/
│   └── netflix_customer_churn.csv
├── Models/
│   └── churn_model.joblib
├── Source/
│   ├── Data_Explore.py
│   ├── Data_Preprosessing.py
│   ├── Model_Training.py
│   └── Model_Evaluation.py
├── .gitignore
├── Main.py
├── prediction.py
├── requirements.txt
└── README.md
```

## 8. Cara Menjalankan Program

### 8.1 Clone Repository

```bash
git clone https://github.com/ALChristos/Machine-Learning.git
cd Machine-Learning/Netflix_Churn_Prediction
```

### 8.2 Membuat Virtual Environment

```bash
python -m venv .venv
```

Aktivasi virtual environment pada Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 8.3 Instalasi Dependency

```bash
python -m pip install -r requirements.txt
```

### 8.4 Mempersiapkan Dataset

Unduh dataset dari sumber Kaggle yang tercantum pada bagian Dataset apabila file CSV belum tersedia.

Letakkan file netflix_customer_churn.csv di dalam direktori Data_Set.

### 8.5 Menjalankan Training dan Evaluasi

```bash
python Main.py
```

Program akan melakukan preprocessing, training, evaluasi, hyperparameter tuning, pengujian akhir, dan penyimpanan model.

### 8.6 Menjalankan Prediksi

```bash
python prediction.py
```

Apabila file model belum tersedia, jalankan Main.py terlebih dahulu.

Pengguna dapat memasukkan 12 fitur pelanggan melalui terminal. Program akan menampilkan informasi pelanggan, status prediksi, dan estimasi probabilitas setiap kelas.

Gunakan file Joblib yang berasal dari sumber terpercaya.

## 9. Fitur Program

- Eksplorasi dan analisis dataset.
- Data cleaning dan preprocessing otomatis.
- Perbandingan dua algoritma klasifikasi.
- Hyperparameter tuning.
- Evaluasi menggunakan berbagai metrik.
- Penyimpanan dan pemuatan model.
- Prediksi pelanggan melalui terminal.
- Validasi input numerik dan kategorikal.
- Tampilan output menggunakan PrettyTable.

## 10. Keterbatasan Penelitian

- Dataset merupakan data sintetis.
- Hasil penelitian belum dapat digeneralisasikan kepada pelanggan Netflix di dunia nyata.
- Penelitian hanya membandingkan dua algoritma klasifikasi.
- Hyperparameter tuning dilakukan pada ruang pencarian yang terbatas.
- Periode pengukuran watch_hours belum dapat dipastikan.
- Satuan avg_watch_time_per_day diasumsikan sebagai jam per hari.
- Mata uang monthly_fee diasumsikan sebagai USD.
- Proses pembentukan target dan waktu pencatatan fitur belum dapat dipastikan sehingga potensi data leakage belum sepenuhnya diketahui.
- Probabilitas yang dihasilkan model belum dikalibrasi dan tidak menjamin kepastian prediksi.
- Keunggulan salah satu algoritma belum diuji signifikansinya secara statistik.

## Dokumentasi Program

### Hasil Training

![Hasil Training](Dokumentasi/Screenshot%202026-12-14%20044815.png)

### Hasil Pengujian Akhir

![Hasil Testing](Dokumentasi/pengujan_akhir.png)

### Input Pelanggan

![Input Pelanggan](Dokumentasi/Predict_test.png)

### Hasil Prediksi

![Hasil Prediksi](Dokumentasi/hasil_perdiksi.png)

## 11. Kesimpulan

Berdasarkan hasil eksperimen, Decision Tree menghasilkan performa yang sedikit lebih tinggi dibandingkan Random Forest pada dataset yang digunakan.

Decision Tree memperoleh accuracy sebesar 98,80% dan F1-Score sebesar 98,81% pada testing set, sedangkan Random Forest memperoleh accuracy sebesar 98,26% dan F1-Score sebesar 98,28%.

Hyperparameter tuning berhasil menemukan konfigurasi terbaik dalam ruang pencarian yang ditentukan, tetapi tidak meningkatkan performa validation dibandingkan konfigurasi awal.

Hasil penelitian menunjukkan bahwa penggunaan algoritma yang lebih kompleks tidak selalu menghasilkan performa yang lebih baik pada setiap dataset.

## 12. Pengembang

**Jovan Christo Alvaro**

Proyek pembelajaran Machine Learning menggunakan Python.

