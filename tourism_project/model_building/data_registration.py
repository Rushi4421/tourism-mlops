import os
from huggingface_hub import HfApi

# token comes from the environment (Colab secret locally, GitHub secret in the workflow)
api = HfApi(token=os.getenv("HF_TOKEN"))
hf_user = api.whoami()["name"]

DATASET_REPO = f"{hf_user}/tourism-package-data"
RAW_FILE = "tourism_project/data/tourism.csv"

# create the dataset repo if it is not there yet, otherwise just reuse it
api.create_repo(repo_id=DATASET_REPO, repo_type="dataset", private=False, exist_ok=True)

api.upload_file(
    path_or_fileobj=RAW_FILE,
    path_in_repo="tourism.csv",
    repo_id=DATASET_REPO,
    repo_type="dataset",
    commit_message="Register raw tourism dataset",
)

print(f"Raw data uploaded to https://huggingface.co/datasets/{DATASET_REPO}")
