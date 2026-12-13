import os
from huggingface_hub import HfApi

api = HfApi(token=os.getenv("HF_TOKEN"))
hf_user = api.whoami()["name"]

SPACE_REPO = f"{hf_user}/tourism-package-predictor"
MODEL_REPO = f"{hf_user}/tourism-package-model"

# Docker space, the Dockerfile in the deployment folder tells it how to run the app
api.create_repo(repo_id=SPACE_REPO, repo_type="space", space_sdk="docker", exist_ok=True)

# tell the app which model repo to read from
api.add_space_variable(repo_id=SPACE_REPO, key="MODEL_REPO", value=MODEL_REPO)

api.upload_folder(
    folder_path="tourism_project/deployment",
    repo_id=SPACE_REPO,
    repo_type="space",
    commit_message="Deploy Streamlit app",
)

print(f"Space is building, check https://huggingface.co/spaces/{SPACE_REPO}")
