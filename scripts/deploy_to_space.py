import os
from pathlib import Path
from huggingface_hub import HfApi, create_repo, upload_folder

def main():
    token = os.environ.get("HF_TOKEN", "").strip()
    space_id = os.environ.get("SPACE_ID", "").strip()
    space_sdk = os.environ.get("SPACE_SDK", "gradio").strip()
    if not token:
        raise SystemExit("Missing HF_TOKEN")
    if not space_id or "/" not in space_id:
        raise SystemExit("SPACE_ID must be like 'username/space-name'")
    api = HfApi(token=token)
    try:
        create_repo(repo_id=space_id, repo_type="space", space_sdk=space_sdk, token=token, exist_ok=True)
    except Exception as e:
        print("create_repo note:", e)
    repo_dir = Path(".")
    upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=str(repo_dir),
        token=token,
        path_in_repo="",
        ignore_patterns=[
            ".git/*",
            "data/*",
            "**/__pycache__/*",
            "*.pyc",
            "hf_cache/*",
            ".venv/*",
            "venv/*",
        ],
    )
    print(f"Deployed to https://huggingface.co/spaces/{space_id}")

if __name__ == "__main__":
    main()
