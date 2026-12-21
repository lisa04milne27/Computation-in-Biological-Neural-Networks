"""Compare sampled complex updates with backprop updates across episodes and layers."""

from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import math


BP_BATCH_SIZE = 200
ALIGNMENT_REFERENCE = "stochastic"  # Must match --alignment-reference used with code/main.py.
RESULTS = (
    Path(__file__).resolve().parents[1]
    / "results_4"
    / f"inner_loop_{ALIGNMENT_REFERENCE}_batch{BP_BATCH_SIZE}"
    / "71"
)


def validate_alignment_reference() -> None:
    arguments_path = RESULTS / "arguments.txt"
    if not arguments_path.is_file():
        raise FileNotFoundError(f"Run DSEF main first; missing run metadata: {arguments_path}")
    metadata = arguments_path.read_text(encoding="utf-8")
    expected = f"alignment_reference: {ALIGNMENT_REFERENCE}"
    if expected not in metadata:
        raise ValueError(
            f"Expected {expected!r} in {arguments_path}. "
            "Set ALIGNMENT_REFERENCE in alignment_angle_bp.py to match the code/main.py run, "
            "or rerun main with the desired --alignment-reference."
        )
EPISODES = range(1, 21)  # Episode files are numbered starting at 1
SINGLE_EPISODE = None  # Set to an episode number (e.g. 5) for its histograms, or None to combine EPISODES.
LAYERS = [0, 1, 2, 3, 4]  # Edit with the layers you want to run (or set to None for all layers)


def compute_cosine_similarity(delta_w_cs: np.ndarray, delta_w_bp: np.ndarray) -> float:
    """Return cosine similarity, or raise when either update is zero."""
    u = np.asarray(delta_w_cs, dtype=np.float64).ravel()
    v = np.asarray(delta_w_bp, dtype=np.float64).ravel()
    if u.shape != v.shape:
        raise ValueError(f"Update shapes differ: complex={u.shape}, BP={v.shape}")

    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u == 0 or norm_v == 0:
        raise ValueError(
            f"Cosine is undefined for a zero update (complex norm={norm_u:g}, BP norm={norm_v:g}). "
            "Regenerate the saved arrays after fixing compute_bp_delta_w."
        )

    return float(np.clip(np.dot(u, v) / (norm_u * norm_v), -1.0, 1.0))


def process_episode(
    episode: int,
    layers: list[int] | None = None,
    *,
    make_plots: bool = True,
) -> dict[int, list[float]]:
    prefix = f"episode_{episode:04d}"
    cs = np.load(RESULTS / f"weight_changes_{prefix}.npy")
    bp = np.load(RESULTS / f"bp_weight_changes_{prefix}.npy")
    cs_shapes = np.load(RESULTS / f"weight_changes_{prefix}_layer_shapes.npy")
    bp_shapes = np.load(RESULTS / f"bp_weight_changes_{prefix}_layer_shapes.npy")

    if cs.ndim != 4 or bp.ndim != 4:
        raise ValueError(f"Expected padded 4D arrays; got complex={cs.shape}, BP={bp.shape}")
    if cs.shape != bp.shape:
        raise ValueError(f"Saved array shapes differ: complex={cs.shape}, BP={bp.shape}")

    sample_count = cs.shape[1]
    if sample_count == 0:
        raise ValueError("No saved weight-update samples were found")
    sample_indices = np.load(RESULTS / f"sample_indices_{prefix}.npy")
    if len(sample_indices) != sample_count:
        raise ValueError(
            f"Expected {sample_count} sample indices, got {len(sample_indices)}"
        )

    target_layers = range(cs.shape[0]) if layers is None else layers
    episode_cosines: dict[int, list[float]] = {}

    for layer in target_layers:
        if not 0 <= layer < cs.shape[0]:
            raise ValueError(f"Layer index {layer} is outside the saved layer range 0..{cs.shape[0] - 1}")
        if cs_shapes[layer].tolist() != bp_shapes[layer].tolist():
            raise ValueError(
                f"Layer {layer} shapes differ: complex={cs_shapes[layer]}, BP={bp_shapes[layer]}"
            )

        cosine_list = []
        rows, cols = map(int, cs_shapes[layer])

        for slot, image_index in enumerate(sample_indices):
            cs_update = cs[layer, slot, :rows, :cols]
            bp_update = bp[layer, slot, :rows, :cols]
            # A zero update has no defined angle. Keep the other valid samples
            # so one frozen/no-op update cannot prevent the episode plots or
            # combined-across-episodes histograms from being written.
            if np.linalg.norm(cs_update) == 0 or np.linalg.norm(bp_update) == 0:
                print(
                    f"Skipping undefined cosine: episode {episode}, layer {layer}, "
                    f"training image {image_index + 1} (one update has zero norm)"
                )
                continue
            cosine = compute_cosine_similarity(cs_update, bp_update)
            angle = math.degrees(math.acos(cosine))
            cosine_list.append(cosine)
            print(
                f"Episode {episode}, layer {layer}, training image {image_index + 1} (zero-based index {image_index}): "
                f"angle={angle:.4f} degrees, cosine={cosine:.8f} "
                f"(complex norm={np.linalg.norm(cs_update):.6g}, "
                f"BP norm={np.linalg.norm(bp_update):.6g})"
            )

        episode_cosines[layer] = cosine_list

        if make_plots:
            plt.hist(cosine_list, bins=20, range=(-1, 1), edgecolor="black")
            plt.xlim(-1, 1)
            plt.axvline(0, color="red", linestyle="--", linewidth=1)
            plt.xlabel("Cosine of alignment angle")
            plt.ylabel("Number of training images")
            plt.title(f"BP alignment angle: episode {episode}, layer {layer}")
            plt.grid(True, alpha=0.3)
            output_path = RESULTS / f"bp_alignment_episode_{episode:04d}_layer_{layer}_hist.png"
            plt.savefig(output_path, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"Saved alignment histogram to {output_path} ({len(cosine_list)} samples)")

    return episode_cosines


def main() -> None:
    validate_alignment_reference()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episode", type=int, default=SINGLE_EPISODE,
        help="Plot all layers for this episode only; otherwise combine EPISODES.",
    )
    args = parser.parse_args()
    if args.episode is not None and args.episode < 1:
        parser.error("--episode must be at least 1")
    episodes = EPISODES if args.episode is None else [args.episode]
    layers = LAYERS if args.episode is None else None
    cosine_by_layer: dict[int, list[float]] = {}
    for episode in episodes:
        for layer, cosines in process_episode(
            episode, layers=layers, make_plots=args.episode is not None
        ).items():
            cosine_by_layer.setdefault(layer, []).extend(cosines)

    if args.episode is not None:
        return

    for layer, cosine_list in cosine_by_layer.items():
        plt.hist(cosine_list, bins=20, range=(-1, 1), edgecolor="black")
        plt.xlim(-1, 1)
        plt.axvline(0, color="red", linestyle="--", linewidth=1)
        plt.xlabel("Cosine of alignment angle")
        plt.ylabel("Number of sampled updates")
        plt.title(f"BP alignment angle: episodes {min(EPISODES)}–{max(EPISODES)}, layer {layer}")
        filename = f"bp_alignment_episodes_{min(episodes):04d}-{max(episodes):04d}_layer_{layer}_hist.png"
        output_path = RESULTS / filename
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Saved alignment histogram to {output_path} ({len(cosine_list)} samples)")


if __name__ == "__main__":
    main()
