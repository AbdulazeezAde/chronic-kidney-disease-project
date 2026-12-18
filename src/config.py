from dataclasses import dataclass
from pathlib import Path

RANDOM_STATE = 42
TARGET_COL = "target"
ID_COLS = ["id", "seqn", "index"]


@dataclass
class PathConfig:
    root: Path = Path(".")
    raw: Path = Path("data/raw")
    processed: Path = Path("data/processed")
    models: Path = Path("models")
    outputs: Path = Path("outputs")
    figures: Path = Path("outputs/figures")
    metrics: Path = Path("outputs/metrics")
    logs: Path = Path("outputs/logs")

    def __post_init__(self):
        self.root = Path(self.root)
        self.raw = Path(self.raw)
        self.processed = Path(self.processed)
        self.models = Path(self.models)
        self.outputs = Path(self.outputs)
        self.figures = Path(self.figures)
        self.metrics = Path(self.metrics)
        self.logs = Path(self.logs)

    def make_dirs(self):
        for p in [
            self.raw,
            self.processed,
            self.models,
            self.outputs,
            self.figures,
            self.metrics,
            self.logs,
        ]:
            p.mkdir(parents=True, exist_ok=True)