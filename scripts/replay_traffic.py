"""Replay REAL tweets through the API to exercise logging and monitoring.

    python scripts/replay_traffic.py --fresh                     # unseen Swahili tweets → stable
    python scripts/replay_traffic.py --fresh --lang hau          # Hausa tweets → drift

The second scenario mimics users sending a language the model was never trained on. Unknown-word
rate and the prediction mix shift, and the monitor flags it.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from fastapi.testclient import TestClient

from swsent.data import download, load_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", default="swa", help="AfriSenti language to replay")
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    log = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
    if a.fresh:
        log.unlink(missing_ok=True)
    download(a.lang)
    test = load_split("test", a.lang)
    # For Swahili use the odd test rows: unseen by the model and not in the monitoring reference.
    pool = test.iloc[1::2] if a.lang == "swa" else test
    texts = pool.text.sample(frac=1, random_state=0).head(a.n).tolist()
    from swsent.api import app
    client = TestClient(app)
    for i in range(0, len(texts), 200):
        client.post("/predict/batch", json={"texts": [t[:2000] for t in texts[i:i + 200]]}
                    ).raise_for_status()
    print(f"replayed {len(texts)} real {a.lang} tweets → {log}")


if __name__ == "__main__":
    main()
