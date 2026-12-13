import os
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import xgboost as xgb

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
THRESHOLD = 0.5

DATA_DIR = "tourism_project/data"
MODEL_DIR = "tourism_project/model_building"
MODEL_FILE = os.path.join(MODEL_DIR, "best_tourism_model_v1.joblib")

NUMERIC_COLS = [
    "Age", "CityTier", "NumberOfPersonVisiting",
    "PreferredPropertyStar", "NumberOfTrips", "Passport",
    "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]

CATEGORICAL_COLS = [
    "TypeofContact", "Occupation", "Gender",
    "MaritalStatus", "Designation",
]

def load_data():
    Xtrain = pd.read_csv(os.path.join(DATA_DIR, "Xtrain.csv"))
    Xtest = pd.read_csv(os.path.join(DATA_DIR, "Xtest.csv"))
    ytrain = pd.read_csv(os.path.join(DATA_DIR, "ytrain.csv"))["ProdTaken"]
    ytest = pd.read_csv(os.path.join(DATA_DIR, "ytest.csv"))["ProdTaken"]
    return Xtrain, Xtest, ytrain, ytest

def evaluate(model, X, y):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)
    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
    }

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    Xtrain, Xtest, ytrain, ytest = load_data()

    print("Training data:", Xtrain.shape)
    print("Testing data:", Xtest.shape)
    print("Training purchase rate:", round(ytrain.mean(), 3))

    preprocessor = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            NUMERIC_COLS,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            CATEGORICAL_COLS,
        ),
    ])

    pos_weight = (ytrain == 0).sum() / (ytrain == 1).sum()

    # Six algorithms with compact hyperparameter searches.
    candidates = {
        "Decision Tree": (
            DecisionTreeClassifier(
                class_weight="balanced", random_state=RANDOM_STATE
            ),
            {
                "model__max_depth": [4, 8, None],
                "model__min_samples_leaf": [2, 5],
            },
        ),
        "Bagging": (
            BaggingClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [50, 100],
                "model__max_samples": [0.8],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [10, None],
                "model__min_samples_leaf": [2],
            },
        ),
        "AdaBoost": (
            AdaBoostClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [50, 100],
                "model__learning_rate": [0.1, 0.5],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 150],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
        "XGBoost": (
            xgb.XGBClassifier(
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                n_jobs=1,
                random_state=RANDOM_STATE,
            ),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
    }

    # Local MLflow tracking; no remote server or account required.
    tracking_path = os.path.abspath("mlflow.db")
    mlflow.set_tracking_uri("sqlite:///" + tracking_path)
    mlflow.set_experiment("tourism-wellness-package")

    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )

    results = []
    fitted_models = {}

    for name, (estimator, parameter_grid) in candidates.items():
        print(f"\n===== Training {name} =====")

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", estimator),
        ])

        search = GridSearchCV(
            pipeline,
            parameter_grid,
            scoring="f1",
            cv=cv,
            n_jobs=2,
            refit=True,
            verbose=0,
        )

        with mlflow.start_run(run_name=name):
            mlflow.log_param("algorithm", name)
            mlflow.log_param("cv_folds", 5)
            mlflow.log_param("selection_metric", "cross_validation_f1")
            mlflow.log_param("decision_threshold", THRESHOLD)
            mlflow.log_param("feature_count", Xtrain.shape[1])
            mlflow.log_param("class_weight_strategy", "balanced where supported")

            search.fit(Xtrain, ytrain)
            best_model = search.best_estimator_

            train_metrics = evaluate(best_model, Xtrain, ytrain)
            test_metrics = evaluate(best_model, Xtest, ytest)

            mlflow.log_metric("best_cv_f1", search.best_score_)
            mlflow.log_metrics({
                "train_" + key: value
                for key, value in train_metrics.items()
            })
            mlflow.log_metrics({
                "test_" + key: value
                for key, value in test_metrics.items()
            })
            mlflow.log_params({
                "best_" + key.replace("model__", ""): value
                for key, value in search.best_params_.items()
            })

            # Log each hyperparameter trial's CV results.
            for i, params in enumerate(search.cv_results_["params"]):
                with mlflow.start_run(
                    run_name=f"{name}_trial_{i+1}", nested=True
                ):
                    mlflow.log_params({
                        key.replace("model__", ""): value
                        for key, value in params.items()
                    })
                    mlflow.log_metric(
                        "cv_f1_mean",
                        search.cv_results_["mean_test_score"][i],
                    )
                    mlflow.log_metric(
                        "cv_f1_std",
                        search.cv_results_["std_test_score"][i],
                    )

            mlflow.sklearn.log_model(
                best_model,
                name="model",
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree",
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
                ],
            )

        fitted_models[name] = best_model

        row = {
            "model": name,
            "cv_f1": search.best_score_,
            "best_params": json.dumps(search.best_params_, default=str),
        }
        row.update({
            "train_" + key: value
            for key, value in train_metrics.items()
        })
        row.update({
            "test_" + key: value
            for key, value in test_metrics.items()
        })
        results.append(row)

        print(
            f"{name}: CV F1={search.best_score_:.3f}, "
            f"Test F1={test_metrics['f1']:.3f}, "
            f"Test Recall={test_metrics['recall']:.3f}, "
            f"Test AUC={test_metrics['roc_auc']:.3f}"
        )

    # Select based on cross-validation score, not test performance.
    results_df = pd.DataFrame(results).sort_values(
        "cv_f1", ascending=False
    ).reset_index(drop=True)

    comparison_path = os.path.join(MODEL_DIR, "model_comparison.csv")
    results_df.to_csv(comparison_path, index=False)

    best_name = results_df.loc[0, "model"]
    best_model = fitted_models[best_name]

    joblib.dump(best_model, MODEL_FILE)

    print("\n===== MODEL COMPARISON =====")
    print(results_df[
        ["model", "cv_f1", "test_accuracy", "test_precision",
         "test_recall", "test_f1", "test_roc_auc"]
    ].round(3).to_string(index=False))

    print("\nSelected model:", best_name)
    print("Selection criterion: highest cross-validation F1")
    print("Saved model:", MODEL_FILE)
    print("Saved comparison:", comparison_path)
    print("MLflow tracking directory:", tracking_path)
    print("\nTraining completed successfully.")

if __name__ == "__main__":
    main()
