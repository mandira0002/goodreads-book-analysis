"""Small helpers so every chart looks and saves the same way."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no GUI window needed
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from .config import IMAGES_DIR  # noqa: E402

sns.set_theme(style="whitegrid")


def save(fig: plt.Figure, name: str, out_dir: Path = IMAGES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
