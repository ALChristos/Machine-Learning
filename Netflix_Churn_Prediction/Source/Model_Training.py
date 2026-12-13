from sklearn.tree import DecisionTreeClassifier as dtc
from sklearn.ensemble import RandomForestClassifier as rfc
from sklearn.model_selection import GridSearchCV
from Source.Data_Preprosessing import pipeline
import joblib

def latih_model(x_train, y_train):
    dt = pipeline(dtc(criterion= "gini", random_state= 1))
    rf = pipeline(rfc(n_estimators= 100, criterion= "gini", random_state= 1))
    
    dt.fit(x_train, y_train)
    rf.fit(x_train, y_train)
    
    return dt, rf

def tuning_model(model, x_train, y_train):
    parameter = {
        "model__max_depth": [3, 5, 7, 10, None],
        "model__min_samples_leaf": [1, 2, 5]
    }

    grid = GridSearchCV(
        estimator=model,
        param_grid=parameter,
        cv=3,
        scoring="f1",
        n_jobs=-1
    )

    grid.fit(x_train, y_train)

    print(f"Parameter Terbaik: {grid.best_params_}")
    print(f"F1 Cross-Validation: {grid.best_score_:.2%}")

    return grid.best_estimator_

def simpan_model(model, model_path):
    model_path.parent.mkdir(exist_ok=True)

    joblib.dump(model, model_path)

    print(f"\nModel berhasil disimpan: {model_path}")