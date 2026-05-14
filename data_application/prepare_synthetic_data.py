from __future__ import annotations

import argparse
from pathlib import Path

from synthetic_panel import (
    DEFAULT_N_HOUSEHOLDS,
    DEFAULT_N_TRIPS,
    ensure_default_bundle,
    save_bundle_npz,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic panel dataset.")
    parser.add_argument("--n-trips", type=int, default=DEFAULT_N_TRIPS)
    parser.add_argument("--n-households", type=int, default=DEFAULT_N_HOUSEHOLDS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default="synthetic_data/synthetic_panel_data.npz",
    )
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    out = base / args.output
    bundle = ensure_default_bundle(
        out,
        n_trips=args.n_trips,
        n_households=args.n_households,
        seed=args.seed,
    )
    save_bundle_npz(bundle, out)
    print(
        f"saved synthetic dataset to {out} | "
        f"T={bundle.Y.shape[0]} | C={bundle.Y.shape[1]} | "
        f"P={bundle.X.shape[1]} | H={len(bundle.house_trip_indices)} | E={bundle.B.shape[0]}"
    )


if __name__ == "__main__":
    main()
