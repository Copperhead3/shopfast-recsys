"""Entrena el modelo SVD con los interactions.csv generados y guarda la versión vigente."""
import json
import os
from pathlib import Path

import pandas as pd

from recsys_core.artifacts import build_artifacts


def main() -> None:
    data_dir = Path(os.getenv("DATA_DIR", "/data"))
    models_dir = Path(os.getenv("MODELS_DIR", "/models"))
    interactions = pd.read_csv(data_dir / "interactions.csv")

    meta = build_artifacts(
        interactions,
        models_dir,
        n_factors=int(os.getenv("N_FACTORS", "50")),
        n_epochs=int(os.getenv("N_EPOCHS", "20")),
        lr=float(os.getenv("LEARNING_RATE", "0.005")),
        reg=float(os.getenv("REG", "0.02")),
        seed=int(os.getenv("SEED", "42")),
        eval_users=int(os.getenv("EVAL_USERS", "2000")),
    )
    print(json.dumps({"event": "training_finished", "version": meta["version"],
                      "metrics": meta["metrics"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
