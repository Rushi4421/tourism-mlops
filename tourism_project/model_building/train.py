import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import xgboost as xgb
from mlflow.tracking import MlflowClient
from huggingface_hub import HfApi, hf_hub_download
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
THRESHOLD = 0.5
MODEL_FILE = "best_tourism_model_v1.joblib"
LOCAL_MODEL_PATH = f"tourism_project/model_building/{MODEL_FILE}"

token = os.getenv("HF_TOKEN")
api = HfApi(token=token)
hf_user = api.whoami()["name"]
DATASET_REPO = f"{hf_user}/tourism-package-data"
MODEL_REPO = f"{hf_user}/tourism-package-model"

# ---------------------------------------------------------------- data
def load_csv(name):
    path = hf_hub_download(repo_id=DATASET_REPO, filename=name, repo_type="dataset", token=token)
    return pd.read_csv(path)

Xtrain, Xtest = load_csv("Xtrain.csv"), load_csv("Xtest.csv")
ytrain, ytest = load_csv("ytrain.csv")["ProdTaken"], load_csv("ytest.csv")["ProdTaken"]
print("train:", Xtrain.shape, "test:", Xtest.shape)

numeric_cols = ["Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
                "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips", "Passport",
                "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome"]
categorical_cols = ["TypeofContact", "Occupation", "Gender", "ProductPitched",
                    "MaritalStatus", "Designation"]

# the preprocessing lives inside the pipeline so the saved model accepts raw rows
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), numeric_cols),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
     categorical_cols),
])

# purchase rate is only ~19%, so use class weights where the model supports it
pos_weight = (ytrain == 0).sum() / (ytrain == 1).sum()

candidates = {
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"model__max_depth": [4, 6, 8, 12, None],
         "model__min_samples_leaf": [1, 5, 10]},
    ),
    "Bagging": (
        BaggingClassifier(random_state=RANDOM_STATE),
        {"model__n_estimators": [50, 100],
         "model__max_samples": [0.7, 1.0],
         "model__max_features": [0.7, 1.0]},
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"model__n_estimators": [100, 200],
         "model__max_depth": [10, 20, None],
         "model__min_samples_leaf": [1, 2]},
    ),
    "AdaBoost": (
        AdaBoostClassifier(random_state=RANDOM_STATE),
        {"model__n_estimators": [50, 100, 200],
         "model__learning_rate": [0.1, 0.5, 1.0]},
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"model__n_estimators": [100, 200],
         "model__learning_rate": [0.05, 0.1],
         "model__max_depth": [3, 5]},
    ),
    "XGBoost": (
        xgb.XGBClassifier(scale_pos_weight=pos_weight, eval_metric="logloss",
                          n_jobs=1, random_state=RANDOM_STATE),
        {"model__n_estimators": [100, 200, 300],
         "model__max_depth": [3, 5, 7],
         "model__learning_rate": [0.05, 0.1]},
    ),
}

def score(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }

# ---------------------------------------------------------------- mlflow
tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("tourism-wellness-package")
print("MLflow tracking uri:", tracking_uri)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results, fitted, run_ids = [], {}, {}

for name, (estimator, grid) in candidates.items():
    print(f"\n--- tuning {name}")
    pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
    search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1)

    with mlflow.start_run(run_name=name) as parent:
        search.fit(Xtrain, ytrain)

        # one child run per hyperparameter combination that was tried
        cvres = search.cv_results_
        for i, params in enumerate(cvres["params"]):
            with mlflow.start_run(run_name=f"{name} | trial {i}", nested=True):
                mlflow.log_params({k.replace("model__", ""): v for k, v in params.items()})
                mlflow.log_metric("cv_f1_mean", cvres["mean_test_score"][i])
                mlflow.log_metric("cv_f1_std", cvres["std_test_score"][i])

        best = search.best_estimator_
        train_m, test_m = score(best, Xtrain, ytrain), score(best, Xtest, ytest)

        mlflow.log_params({k.replace("model__", ""): v for k, v in search.best_params_.items()})
        mlflow.log_metric("cv_f1_best", search.best_score_)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_m.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
        mlflow.set_tag("threshold", THRESHOLD)
        mlflow.sklearn.log_model(best, name="model", serialization_format="cloudpickle")

        fitted[name], run_ids[name] = best, parent.info.run_id

    row = {"model": name, "cv_f1": search.best_score_}
    row.update({f"train_{k}": v for k, v in train_m.items()})
    row.update({f"test_{k}": v for k, v in test_m.items()})
    row["best_params"] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    results.append(row)
    print(f"{name}: cv_f1={search.best_score_:.3f} test_f1={test_m['f1']:.3f} "
          f"test_recall={test_m['recall']:.3f} test_auc={test_m['roc_auc']:.3f}")

# ---------------------------------------------------------------- pick the winner
results_df = pd.DataFrame(results).sort_values("test_f1", ascending=False).reset_index(drop=True)
results_df.to_csv("tourism_project/model_building/model_comparison.csv", index=False)
print("\n", results_df[["model", "cv_f1", "test_accuracy", "test_precision",
                         "test_recall", "test_f1", "test_roc_auc"]].round(3).to_string(index=False))

best_name = results_df.loc[0, "model"]
print("\nbest model:", best_name)
MlflowClient().set_tag(run_ids[best_name], "selected_for_deployment", "true")

joblib.dump(fitted[best_name], LOCAL_MODEL_PATH)

# ---------------------------------------------------------------- register on the hub
api.create_repo(repo_id=MODEL_REPO, repo_type="model", private=False, exist_ok=True)
api.upload_file(
    path_or_fileobj=LOCAL_MODEL_PATH,
    path_in_repo=MODEL_FILE,
    repo_id=MODEL_REPO,
    repo_type="model",
    commit_message=f"Upload best model ({best_name})",
)
print(f"Model registered at https://huggingface.co/{MODEL_REPO}")
