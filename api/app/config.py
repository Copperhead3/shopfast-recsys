import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    api_key: str
    data_dir: str
    models_dir: str
    state_db: str
    rate_limit_per_min: int
    log_level: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            api_key=os.environ.get("API_KEY", ""),
            data_dir=os.environ.get("DATA_DIR", "/data"),
            models_dir=os.environ.get("MODELS_DIR", "/models"),
            state_db=os.environ.get("STATE_DB", "/state/interactions.db"),
            rate_limit_per_min=int(os.environ.get("RATE_LIMIT_PER_MIN", "100")),
            log_level=os.environ.get("LOG_LEVEL", "INFO"),
        )
