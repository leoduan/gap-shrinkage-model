from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D


os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")


STRUCTURE = {
    "ALCOHOLIC BEVERAGES": ["BEER", "LIQUOR", "WINE"],
    "DAIRY": [
        "BUTTER AND MARGARINE",
        "CHEESE",
        "COT CHEESE, SOUR CREAM, TOPPINGS",
        "DOUGH PRODUCTS",
        "EGGS",
        "MILK",
        "PUDDING, DESSERTS-DAIRY",
        "SNACKS, SPREADS, DIPS-DAIRY",
        "YOGURT",
    ],
    "DELI": ["DRESSINGS/SALADS/PREP FOODS-DELI"],
    "FRESH PRODUCE": ["FRESH PRODUCE"],
    "FROZEN FOODS": [
        "BAKED GOODS-FROZEN",
        "BREAKFAST FOODS-FROZEN",
        "DESSERTS/FRUITS/TOPPINGS-FROZEN",
        "ICE",
        "ICE CREAM, NOVELTIES",
        "JUICES, DRINKS-FROZEN",
        "PIZZA/SNACKS/HORS DOEURVES-FRZN",
        "PREPARED FOODS-FROZEN",
        "UNPREP MEAT/POULTRY/SEAFOOD-FRZN",
        "VEGETABLES-FROZEN",
    ],
    "PACKAGED MEAT": ["FRESH MEAT", "PACKAGED MEATS-DELI"],
}

BOX_COLORS = {
    "ROOT": "#D9D9D9",
    "ALCOHOLIC BEVERAGES": "#E6C7B8",
    "DAIRY": "#D7E8D2",
    "DELI": "#E9E0B8",
    "FRESH PRODUCE": "#D1E6DE",
    "FROZEN FOODS": "#D7E1F0",
    "PACKAGED MEAT": "#E3D2DE",
}

SCALE = 1.4
R_DEPT = 1.25
R_LEAF = 3.05
DEPT_GAP_DEG = 8
LEAF_SPREAD = 0.05
FIGSIZE = (20, 20)
X_LIM = (-4.6, 4.6)
Y_LIM = (-4.6, 4.6)
TITLE_Y = 4.05
CAPTION_Y = -4.15
BOX_ALPHA = 1.0


def wrap_label(label: str, max_len: int = 18) -> str:
    if len(label) <= max_len:
        return label
    tokens = label.replace("/", "/ ").split()
    lines: list[str] = []
    cur = ""
    for tok in tokens:
        tok = tok.replace("/ ", "/")
        cand = tok if not cur else cur + " " + tok
        if len(cand) <= max_len:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = tok
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def compute_sector_angles(structure: dict[str, list[str]]) -> list[tuple[float, float]]:
    counts = [len(v) for v in structure.values()]
    weights = np.array(counts, dtype=float)
    weights = weights / weights.sum()
    start = np.deg2rad(90)
    gap = np.deg2rad(DEPT_GAP_DEG)
    full = 2 * np.pi - gap * len(structure)
    angles: list[tuple[float, float]] = []
    cur = start
    for w in weights:
        span = full * w
        a0 = cur
        a1 = cur - span
        angles.append((a0, a1))
        cur = a1 - gap
    return angles


def leaf_angles(a0: float, a1: float, n: int, amid: float) -> list[float] | np.ndarray:
    if n == 1:
        return [amid]
    return np.linspace(a0 - LEAF_SPREAD, a1 + LEAF_SPREAD, n)


def add_rotated_box(
    ax: plt.Axes,
    center_xy: np.ndarray,
    width: float,
    height: float,
    rotation_deg: float,
    facecolor: str,
    linewidth: float,
    zorder: int,
) -> None:
    rect = Rectangle(
        (-width / 2, -height / 2),
        width,
        height,
        facecolor=facecolor,
        edgecolor="black",
        alpha=BOX_ALPHA,
        linewidth=linewidth,
        zorder=zorder,
    )
    rect.set_transform(
        Affine2D().rotate_deg(rotation_deg).translate(center_xy[0], center_xy[1]) + ax.transData
    )
    ax.add_patch(rect)


def main() -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_aspect("equal")
    ax.axis("off")

    angles = compute_sector_angles(STRUCTURE)

    for (dept, leaves), (a0, a1) in zip(STRUCTURE.items(), angles):
        amid = 0.5 * (a0 + a1)
        dept_xy = np.array([R_DEPT * np.cos(amid), R_DEPT * np.sin(amid)])
        ax.plot([0, dept_xy[0]], [0, dept_xy[1]], color="black", lw=1.3, zorder=1)

        for ang in leaf_angles(a0, a1, len(leaves), amid):
            leaf_xy = np.array([R_LEAF * np.cos(ang), R_LEAF * np.sin(ang)])
            ax.plot([dept_xy[0], leaf_xy[0]], [dept_xy[1], leaf_xy[1]], color="black", lw=1.0, zorder=1)

    root_w = 0.8 * SCALE
    root_h = 0.5 * SCALE
    root = Rectangle(
        (-root_w / 2, -root_h / 2),
        root_w,
        root_h,
        facecolor=BOX_COLORS["ROOT"],
        edgecolor="black",
        alpha=BOX_ALPHA,
        linewidth=1.8,
        zorder=5,
    )
    ax.add_patch(root)
    ax.text(0, 0, "All\nCategories", color="black", ha="center", va="center", fontsize=21, fontweight="bold", zorder=6)

    for (dept, leaves), (a0, a1) in zip(STRUCTURE.items(), angles):
        amid = 0.5 * (a0 + a1)
        dept_xy = np.array([R_DEPT * np.cos(amid), R_DEPT * np.sin(amid)])
        deg = np.rad2deg(amid)
        rot = deg if -90 <= deg <= 90 else deg + 180

        dept_label = wrap_label(dept, 14)
        dept_lines = dept_label.count("\n") + 1
        dept_w = (0.35 + 0.04 * max(len(s) for s in dept_label.split("\n"))) * SCALE
        dept_h = (0.1 + 0.080 * dept_lines) * SCALE
        add_rotated_box(ax, dept_xy, dept_w, dept_h, rot, BOX_COLORS[dept], linewidth=1.4, zorder=4)
        ax.text(
            dept_xy[0],
            dept_xy[1],
            dept_label,
            color="black",
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            rotation=rot,
            rotation_mode="anchor",
            zorder=5,
        )

        for leaf, ang in zip(leaves, leaf_angles(a0, a1, len(leaves), amid)):
            leaf_xy = np.array([R_LEAF * np.cos(ang), R_LEAF * np.sin(ang)])
            deg = np.rad2deg(ang)
            rot = deg if -90 <= deg <= 90 else deg + 180

            label = wrap_label(leaf, 20)
            lines = label.count("\n") + 1
            max_chars = max(len(s) for s in label.split("\n"))
            leaf_w = (0.8 + 0.018 * max_chars) * SCALE
            leaf_h = (0.13 + 0.050 * lines) * SCALE
            add_rotated_box(ax, leaf_xy, leaf_w, leaf_h, rot, BOX_COLORS[dept], linewidth=1.1, zorder=3)
            ax.text(
                leaf_xy[0],
                leaf_xy[1],
                label,
                fontsize=15,
                ha="center",
                va="center",
                rotation=rot,
                rotation_mode="anchor",
                color="black",
                zorder=4,
            )

    # ax.text(0, TITLE_Y, "Fused Shrinkage Taxonomy", ha="center", va="bottom", fontsize=20, fontweight="bold", color="black")
    # ax.text(
    #     0,
    #     CAPTION_Y,
    #     "Radial category tree; the penalty graph is complete, with stronger within-department fusion.",
    #     ha="center",
    #     va="top",
    #     fontsize=10.5,
    #     color="black",
    # )
    ax.set_xlim(*X_LIM)
    ax.set_ylim(*Y_LIM)

    out = Path(__file__).resolve().parent / "fused_shrinkage_taxonomy_tree.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(out)


if __name__ == "__main__":
    main()
