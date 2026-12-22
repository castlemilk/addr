import os
import sys
from pathlib import Path

# Opt out before ONNX Runtime starts its uploader. The macOS worker can
# crash during shutdown, including in the separate training interpreter.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
