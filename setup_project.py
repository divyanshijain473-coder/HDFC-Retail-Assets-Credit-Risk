import hashlib
import urllib.request
import zipfile
from pathlib import Path

def setup_project():
    # 1. Create PRD Section 5.5 directory structure
    dirs = [
        "data/raw",
        "data/processed",
        "data/exports",
        "notebooks",
        "src",
        "sql",
        "models",
        "dashboard/screenshots",
        "docs/evidence",
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        (Path(d) / ".gitkeep").touch()

    # 2. Create .gitignore (prevents committing raw data, DBs, or large models)
    gitignore_content = """# Data & Databases
data/raw/*
!data/raw/checksum.txt
*.db
*.sqlite

# Environment & Secrets
.env
.venv/
venv/
__pycache__/
.ipynb_checkpoints/

# Models
models/*.joblib
"""
    Path(".gitignore").write_text(gitignore_content.strip() + "\n")

    # 3. Create requirements.txt
    reqs = """pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
xlrd>=2.0.1
openpyxl>=3.1.0
sqlalchemy>=2.0.0
scikit-learn>=1.3.0
xgboost>=2.0.0
imbalanced-learn>=0.11.0
shap>=0.43.0
joblib>=1.3.0
streamlit>=1.32.0
plotly>=5.18.0
"""
    Path("requirements.txt").write_text(reqs.strip() + "\n")

    # 4. Create empty placeholder docs from PRD
    doc_files = [
        "README.md",
        "docs/data_dictionary.md",
        "docs/model_evaluation.md",
        "docs/model_card.md",
        "docs/assumptions_log.md",
        "sql/schema.sql",
    ]
    for f in doc_files:
        p = Path(f)
        if not p.exists():
            p.touch()

    # 5. Download & extract UCI Dataset (ID 350)
    raw_dir = Path("data/raw")
    zip_path = raw_dir / "default_of_credit_card_clients.zip"
    xls_path = raw_dir / "default of credit card clients.xls"
    url = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"

    if not xls_path.exists():
        print("Downloading UCI dataset...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
        zip_path.unlink()  # Remove zip after extraction

    # 6. Generate MD5 checksum
    md5_hash = hashlib.md5(xls_path.read_bytes()).hexdigest()
    (raw_dir / "checksum.txt").write_text(f"{md5_hash}  {xls_path.name}\n")
    print(f"Setup complete. Raw data verified | MD5: {md5_hash}")

if __name__ == "__main__":
    setup_project()