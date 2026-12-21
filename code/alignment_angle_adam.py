"""Plot per-layer Adam update alignment against its saved gradient reference."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results_4" / "adam" / "70"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, default=None)
    args = parser.parse_args()
    episodes = [args.episode] if args.episode is not None else sorted(
        int(p.stem.rsplit("_", 1)[1]) for p in RESULTS.glob("adam_weight_changes_episode_*.npz")
    )
    if not episodes:
        parser.error("No Adam diagnostics found; run training with code/main.py first")
    collected = {}
    for episode in episodes:
        with np.load(RESULTS / f"adam_weight_changes_episode_{episode:04d}.npz") as updates, \
             np.load(RESULTS / f"adam_reference_changes_episode_{episode:04d}.npz") as refs:
            for layer in range(1, 6):
                u, v = updates[f"layer_{layer}"], refs[f"layer_{layer}"]
                if u.shape != v.shape:
                    raise ValueError(f"Episode {episode}, layer {layer}: shapes differ")
                dots = np.sum(u * v, axis=(1, 2))
                norms = np.linalg.norm(u.reshape(len(u), -1), axis=1) * np.linalg.norm(v.reshape(len(v), -1), axis=1)
                cosines = np.divide(dots, norms, out=np.full_like(dots, np.nan, dtype=float), where=norms > 0)
                collected.setdefault(layer, []).extend(cosines[np.isfinite(cosines)].tolist())
    for layer, values in collected.items():
        plt.hist(values, bins=20, range=(-1, 1), edgecolor="black")
        plt.xlim(-1, 1)
        plt.axvline(0, color="red", linestyle="--", linewidth=1)
        plt.xlabel("Cosine similarity with gradient reference")
        plt.ylabel("Number of sampled updates")
        plt.title(f"Adam alignment: layer {layer}, episodes {min(episodes)}–{max(episodes)}")
        plt.tight_layout()
        output = RESULTS / f"adam_alignment_layer_{layer}_episodes_{min(episodes):04d}-{max(episodes):04d}.png"
        plt.savefig(output, dpi=200)
        plt.close()
        print(f"Saved {output} ({len(values)} samples)")


if __name__ == "__main__":
    main()
