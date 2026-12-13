from pathlib import Path
from Source.Data_Explore import *
from Source.Data_Preprosessing import *
from Source.Model_Training import *
from Source.Model_Evaluation import *

def main():
    base_directory = Path(__file__).resolve().parent
    file_path = base_directory/"Data_Set"/"netflix_customer_churn.csv"
    
    raw_data = load_data(file_path)
    data = remove_data_invalid(raw_data) #Data Cleaning
    
    eksplorasi_data(raw_data) #Eksplore data
    
    x,y = fitur_target(data)
    x_train, x_val, x_test, y_train, y_val, y_test = data_split(x, y)
    
    korelasi_data(x_train.join(y_train)) #Korelasi fitur dengan target
    
    dt, rf = latih_model(x_train, y_train)

    evaluasi_model(dt, x_val, y_val, "Decision Tree")
    evaluasi_model(rf, x_val, y_val, "Random Forest")
        
    ringkasan_training(dt, rf, x_train, y_train)
    
    print("\n==== TUNING DECISION TREE ====")
    dt_tuned = tuning_model(dt, x_train, y_train)

    print("\n==== TUNING RANDOM FOREST ====")
    rf_tuned = tuning_model(rf, x_train, y_train)

    evaluasi_model(dt_tuned, x_val, y_val, "Decision Tree Tuned")
    evaluasi_model(rf_tuned, x_val, y_val, "Random Forest Tuned")
    
    print("\n==== HASIL SETELAH TUNING ====")
    ringkasan_training(dt_tuned, rf_tuned, x_train, y_train)
    
    best_model = dt_tuned

    print("\n==== PENGUJIAN AKHIR MODEL ====")
    evaluasi_model(dt_tuned, x_test, y_test, "Decision Tree Testing")
    evaluasi_model(rf_tuned, x_test, y_test, "Random Forest Testing")
    
    model_path = base_directory / "Models" / "churn_model.joblib"
    simpan_model(best_model, model_path)
    
if __name__ == "__main__":
    main()
    #Note: Comment adalah bentuk penanda dan dokumentasi

