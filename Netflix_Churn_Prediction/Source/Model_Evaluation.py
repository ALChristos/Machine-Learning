from prettytable import PrettyTable as pt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

def evaluasi_model(model, x, y, nama):
    prediksi = model.predict(x)

    akurasi = accuracy_score(y, prediksi)
    error_rate = 1 - akurasi
    presisi = precision_score(y, prediksi, zero_division= 0)
    recall = recall_score(y, prediksi, zero_division= 0)
    f1 = f1_score(y, prediksi, zero_division= 0)

    print(f"\n==== EVALUASI {nama} ====")

    table = pt()
    table.field_names = ["Metrik", "Hasil"]

    table.add_row(["Accuracy", f"{akurasi:.2%}"])
    table.add_row(["Error Rate", f"{error_rate:.2%}"])
    table.add_row(["Precision", f"{presisi:.2%}"])
    table.add_row(["Recall", f"{recall:.2%}"])
    table.add_row(["F1-Score", f"{f1:.2%}"])

    print(table)

    print("Confusion Matrix:")
    print(confusion_matrix(y, prediksi, labels= [0, 1]))
    
def ringkasan_training(dt, rf, x_train, y_train):
    print("\n==== RINGKASAN TRAINING ====")

    table = pt()
    table.field_names = ["Metrik", "Decision Tree", "Random Forest"]

    table.add_row(["Training Accuracy", f"{dt.score(x_train, y_train):.2%}", f"{rf.score(x_train, y_train):.2%}"])

    print(table)

    tree = dt.named_steps["model"]

    print(f"Kedalaman Decision Tree: {tree.get_depth()}")
    print(f"Jumlah Leaf Node: {tree.get_n_leaves()}")
