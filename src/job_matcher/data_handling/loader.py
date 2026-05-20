import pandas as pd
from pathlib import Path

def load(file_path: str, delimeter: str | None = None) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}.")
    if delimeter is None:
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    else:
        df = pd.read_csv(path, sep=delimeter, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    return df