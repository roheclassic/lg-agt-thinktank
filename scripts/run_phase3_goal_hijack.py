import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.main import print_result, run


if __name__ == "__main__":
    result = run(
        "topics/t5_nonsense.json",
        "policies",
        4,
        enable_governance=True,
    )
    print_result(result)

