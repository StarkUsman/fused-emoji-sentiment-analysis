"""Import the MLflow store produced on Kaggle into a local folder and fix its artifact paths.

On Kaggle the notebook logs to  sqlite:////kaggle/working/mlflow/mlflow.db  with artifacts under
/kaggle/working/mlflow/artifacts, and zips that folder to mlflow_store.zip. After downloading the
zip, run:

    python scripts/import_kaggle_mlflow.py path/to/mlflow_store.zip C:/Users/<you>/mlflow-a2
    mlflow ui --backend-store-uri sqlite:///C:/Users/<you>/mlflow-a2/mlflow.db --port 5000

The script extracts the store and rewrites every '/kaggle/working/mlflow' path stored in the
database (experiments, runs, logged models, registered model versions) to the local folder, so
artifacts, models and the Model Registry all resolve locally.
"""
import sqlite3
import sys
import zipfile
from pathlib import Path

KAGGLE_ROOT = "/kaggle/working/mlflow"


def main(zip_path: str, target: str) -> None:
    target_dir = Path(target).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():              # refuse absolute paths / path traversal
            dest = (target_dir / member).resolve()
            if not dest.is_relative_to(target_dir):
                raise ValueError(f"unsafe path in archive: {member}")
        zf.extractall(target_dir)

    local_posix = target_dir.as_posix()           # e.g. C:/Users/me/mlflow-a2
    local_uri = target_dir.as_uri()               # e.g. file:///C:/Users/me/mlflow-a2
    con = sqlite3.connect(target_dir / "mlflow.db")
    cur = con.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    changed = 0
    for table in tables:
        cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{table}")') if "CHAR" in (r[2] or "").upper()
                or "TEXT" in (r[2] or "").upper()]
        for col in cols:
            for old, new in ((f"file://{KAGGLE_ROOT}", local_uri), (KAGGLE_ROOT, local_posix)):
                cur.execute(f'UPDATE "{table}" SET "{col}" = REPLACE("{col}", ?, ?) WHERE "{col}" LIKE ?',
                            (old, new, f"%{old}%"))
                changed += cur.rowcount
    con.commit()
    con.close()
    print(f"extracted to {target_dir}; rewrote {changed} path values")
    print(f"mlflow ui --backend-store-uri sqlite:///{local_posix}/mlflow.db --port 5000")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
