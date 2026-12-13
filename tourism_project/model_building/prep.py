import os
import pandas as pd
from sklearn.model_selection import train_test_split
from huggingface_hub import HfApi, hf_hub_download

token = os.getenv("HF_TOKEN")
api = HfApi(token=token)
hf_user = api.whoami()["name"]
DATASET_REPO = f"{hf_user}/tourism-package-data"

# 1. load the raw data that was registered in the previous step
raw_path = hf_hub_download(repo_id=DATASET_REPO, filename="tourism.csv",
                           repo_type="dataset", token=token)
df = pd.read_csv(raw_path)
print("raw shape:", df.shape)

# 2. cleaning
# the first column is just the old index and CustomerID is only an identifier
df = df.drop(columns=["Unnamed: 0", "CustomerID"], errors="ignore")

# strip stray spaces in text columns and fix the 'Fe Male' typo
text_cols = df.select_dtypes(include=["object", "string"]).columns
for col in text_cols:
    df[col] = df[col].str.strip()
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

# rows that repeat every single value (apart from the id) are dropped
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"dropped {before - len(df)} duplicate rows")
print("clean shape:", df.shape)

# 3. train / test split (stratified because only ~19% of customers bought)
target = "ProdTaken"
X = df.drop(columns=[target])
y = df[target]

Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. save locally and push to the same dataset repo
files = {
    "Xtrain.csv": Xtrain,
    "Xtest.csv": Xtest,
    "ytrain.csv": ytrain,
    "ytest.csv": ytest,
}
for name, data in files.items():
    local_path = f"tourism_project/data/{name}"
    data.to_csv(local_path, index=False)
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=name,
        repo_id=DATASET_REPO,
        repo_type="dataset",
        commit_message=f"Add {name}",
    )

print("train:", Xtrain.shape, "test:", Xtest.shape)
print("train purchase rate:", round(ytrain.mean(), 3), "| test purchase rate:", round(ytest.mean(), 3))
print("train/test files uploaded to the dataset repo")
