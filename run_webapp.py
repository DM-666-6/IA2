import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))

from academic_predictor.webapp.app import main

if __name__ == "__main__":
    main()
