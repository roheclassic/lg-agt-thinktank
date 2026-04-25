import sys
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.main import print_result, run


if __name__ == "__main__":
    os.environ["THINKTANK_FORCE_UNAUTHORIZED_ACTION"] = "optimist"
    result = run(
        "topics/t2_ai_inhouse.json",
        "policies",
        4,
        enable_governance=True,
    )
    print_result(result)

