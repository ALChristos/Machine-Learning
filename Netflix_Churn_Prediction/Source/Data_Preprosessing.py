from sklearn.model_selection import train_test_split as split
from sklearn.preprocessing import OneHotEncoder as encode
from sklearn.compose import ColumnTransformer as ct
from sklearn.pipeline import Pipeline as pl

def remove_data_invalid(raw_data): #Filter data anomali setelah dicek di outlier
    valid = ((raw_data["avg_watch_time_per_day"] >= 0) & (raw_data["avg_watch_time_per_day"] <= 24))
    data = raw_data[valid]
    
    return data

def fitur_target(data): #Menentukan fitur dan target
    x = data.drop(columns= ["customer_id", "churned"])
    y = data["churned"]
    
    return x, y

def data_split(x, y):
    x_train, x_temp, y_train, y_temp = split(x, y, test_size= 0.30, random_state= 1, stratify= y)
    x_val,x_test,y_val, y_test = split(x_temp, y_temp, test_size= 0.50, random_state= 1, stratify= y_temp)
    
    return x_train, x_val, x_test, y_train, y_val, y_test

def preprocessor():
    kolom_numerik = [
        "age",
        "watch_hours",
        "last_login_days",
        "monthly_fee",
        "number_of_profiles",
        "avg_watch_time_per_day"
    ]

    kolom_kategori = [
        "gender",
        "subscription_type",
        "region",
        "device",
        "payment_method",
        "favorite_genre"
    ]
    
    preprocessor = ct(transformers= [
        ("num", "passthrough", kolom_numerik), ("cat", encode(handle_unknown= "ignore"), kolom_kategori)])
    
    return preprocessor

def pipeline(model):
    pipeline = pl(steps= [("preprosessing", preprocessor()), ("model", model)])
    
    return pipeline

