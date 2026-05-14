from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np


DEFAULT_N_TRIPS = 803
DEFAULT_N_HOUSEHOLDS = 793
DEFAULT_Q = 5
DEFAULT_SEED = 42
EPS = 1e-8

COV_NAMES = [
    "total_spent",
    "total_quantity",
    "avg_price",
    "Q_2",
    "Q_3",
    "Q_4",
    "region_Northeast",
    "region_South",
    "region_West",
]

DEPARTMENT_CATEGORIES: dict[str, list[str]] = {
    "ALCOHOLIC BEVERAGES": [
        "BEER",
        "LIQUOR",
        "WINE",
    ],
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
    "DELI": [
        "DRESSINGS/SALADS/PREP FOODS-DELI",
    ],
    "FRESH PRODUCE": [
        "FRESH PRODUCE",
    ],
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
    "PACKAGED MEAT": [
        "FRESH MEAT",
        "PACKAGED MEATS-DELI",
    ],
}


@dataclass
class DataBundle:
    X: np.ndarray
    Y: np.ndarray
    h_idx: np.ndarray
    category_cols: list[str]
    cov_names: list[str]
    dept_list: list[str]
    B: np.ndarray
    same_dept_edge: np.ndarray
    house_trip_indices: list[np.ndarray]
    LambdaB: np.ndarray
    BtLam: np.ndarray


def _flatten_categories() -> tuple[list[str], list[str]]:
    cats: list[str] = []
    depts: list[str] = []
    for dept, subcats in DEPARTMENT_CATEGORIES.items():
        for subcat in subcats:
            cats.append(subcat)
            depts.append(dept)
    return cats, depts


def _graph_mats(dept_list: list[str], omega_cross: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c = len(dept_list)
    edges = list(combinations(range(c), 2))
    b = np.zeros((len(edges), c), dtype=np.float64)
    for e, (j, jp) in enumerate(edges):
        b[e, j] = 1.0
        b[e, jp] = -1.0
    same = np.array([dept_list[j] == dept_list[jp] for j, jp in edges], dtype=bool)
    lam = np.where(same, 1.0, omega_cross).astype(np.float64)
    lambda_b = lam[:, None] * b
    bt_lam = b.T * lam[None, :]
    return b, same, lambda_b, bt_lam


def _household_index(n_trips: int, n_households: int, rng: np.random.Generator) -> tuple[np.ndarray, list[np.ndarray]]:
    if n_trips < n_households:
        base = np.arange(n_trips, dtype=np.int64)
    else:
        extras = rng.choice(n_households, size=n_trips - n_households, replace=True)
        base = np.concatenate([np.arange(n_households, dtype=np.int64), extras])
    rng.shuffle(base)
    house_trip_indices = [np.flatnonzero(base == h) for h in range(n_households)]
    return base, house_trip_indices


def _simulate_design(n_trips: int, rng: np.random.Generator) -> np.ndarray:
    total_spent = rng.lognormal(mean=3.0, sigma=0.45, size=n_trips)
    total_quantity = rng.gamma(shape=3.0, scale=2.0, size=n_trips)
    avg_price = rng.lognormal(mean=0.6, sigma=0.25, size=n_trips)

    quarter = rng.choice([1, 2, 3, 4], size=n_trips, p=[0.24, 0.25, 0.27, 0.24])
    region = rng.choice(
        ["Midwest", "Northeast", "South", "West"],
        size=n_trips,
        p=[0.27, 0.22, 0.33, 0.18],
    )

    cont = np.column_stack([total_spent, total_quantity, avg_price]).astype(np.float64)
    cont = (cont - cont.mean(axis=0)) / (cont.std(axis=0) + EPS)

    q2 = (quarter == 2).astype(np.float64)
    q3 = (quarter == 3).astype(np.float64)
    q4 = (quarter == 4).astype(np.float64)
    northeast = (region == "Northeast").astype(np.float64)
    south = (region == "South").astype(np.float64)
    west = (region == "West").astype(np.float64)

    return np.column_stack([cont, q2, q3, q4, northeast, south, west])


def _department_base_coefficients() -> dict[str, np.ndarray]:
    return {
        "ALCOHOLIC BEVERAGES": np.array([0.20, 0.15, 0.28, -0.12, 0.05, -0.08, -0.05, -0.18, -0.06]),
        "DAIRY": np.array([0.05, 0.32, -0.10, -0.08, -0.03, -0.07, -0.10, -0.16, -0.08]),
        "DELI": np.array([0.04, 0.28, 0.02, -0.03, -0.02, -0.03, -0.04, -0.08, -0.04]),
        "FRESH PRODUCE": np.array([0.03, 0.45, -0.12, 0.02, 0.00, -0.01, 0.01, -0.05, -0.02]),
        "FROZEN FOODS": np.array([0.10, 0.36, 0.01, -0.10, -0.05, -0.09, -0.08, -0.16, -0.09]),
        "PACKAGED MEAT": np.array([0.11, 0.30, 0.05, -0.04, -0.03, -0.04, -0.05, -0.10, -0.05]),
    }


def _simulate_theta_true(category_cols: list[str], dept_list: list[str], rng: np.random.Generator) -> np.ndarray:
    p = len(COV_NAMES)
    theta = np.zeros((len(category_cols), p), dtype=np.float64)
    base_map = _department_base_coefficients()

    for j, (cat, dept) in enumerate(zip(category_cols, dept_list)):
        theta[j] = base_map[dept] + rng.normal(scale=0.06, size=p)
        if cat == "LIQUOR":
            theta[j, 2] += 0.55
            theta[j, 4] += 0.35
        if cat == "ICE":
            theta[j, 4] += 1.15
            theta[j, 1] += 0.55
        if cat == "PUDDING, DESSERTS-DAIRY":
            theta[j, 1] += 0.90
        if cat == "JUICES, DRINKS-FROZEN":
            theta[j, 1] += 0.45
        if cat == "FRESH PRODUCE":
            theta[j, 1] += 0.30
            theta[j, 8] += 0.06
        if cat == "WINE":
            theta[j, 8] -= 0.18
    return theta


def build_synthetic_bundle(
    n_trips: int = DEFAULT_N_TRIPS,
    n_households: int = DEFAULT_N_HOUSEHOLDS,
    q: int = DEFAULT_Q,
    seed: int = DEFAULT_SEED,
    omega_cross: float = 0.5,
) -> DataBundle:
    rng = np.random.default_rng(seed)
    category_cols, dept_list = _flatten_categories()
    x = _simulate_design(n_trips, rng)
    h_idx, house_trip_indices = _household_index(n_trips, n_households, rng)

    theta_true = _simulate_theta_true(category_cols, dept_list, rng)
    w_true = rng.normal(scale=0.30, size=(len(category_cols), q))
    gamma_true = np.abs(rng.normal(loc=0.35, scale=0.20, size=(n_households, q)))
    gamma_true = np.clip(gamma_true, 0.02, None)

    household_effect = gamma_true[h_idx] @ w_true.T
    mu = x @ theta_true.T + household_effect
    latent = mu + rng.normal(size=mu.shape)
    y = (latent > 0.0).astype(np.float64)

    # Avoid degenerate all-0/all-1 categories by flipping a few entries if needed.
    for j in range(y.shape[1]):
        rate = y[:, j].mean()
        if rate <= 0.02:
            idx = rng.choice(n_trips, size=max(5, n_trips // 20), replace=False)
            y[idx, j] = 1.0
        elif rate >= 0.98:
            idx = rng.choice(n_trips, size=max(5, n_trips // 20), replace=False)
            y[idx, j] = 0.0

    b, same, lambda_b, bt_lam = _graph_mats(dept_list, omega_cross=omega_cross)
    return DataBundle(
        X=x.astype(np.float64),
        Y=y.astype(np.float64),
        h_idx=h_idx.astype(np.int64),
        category_cols=category_cols,
        cov_names=COV_NAMES.copy(),
        dept_list=dept_list,
        B=b,
        same_dept_edge=same,
        house_trip_indices=house_trip_indices,
        LambdaB=lambda_b,
        BtLam=bt_lam,
    )


def save_bundle_npz(bundle: DataBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=bundle.X.astype(np.float32),
        Y=bundle.Y.astype(np.float32),
        h_idx=bundle.h_idx.astype(np.int32),
        category_cols=np.array(bundle.category_cols),
        cov_names=np.array(bundle.cov_names),
        dept_list=np.array(bundle.dept_list),
        B=bundle.B.astype(np.float32),
        same_dept_edge=bundle.same_dept_edge.astype(np.int8),
        LambdaB=bundle.LambdaB.astype(np.float32),
        BtLam=bundle.BtLam.astype(np.float32),
        house_counts=np.array([idx.size for idx in bundle.house_trip_indices], dtype=np.int32),
    )


def load_bundle_npz(path: Path) -> DataBundle:
    data = np.load(path, allow_pickle=True)
    h_idx = data["h_idx"].astype(np.int64)
    n_households = int(h_idx.max()) + 1
    house_trip_indices = [np.flatnonzero(h_idx == h) for h in range(n_households)]
    return DataBundle(
        X=data["X"].astype(np.float64),
        Y=data["Y"].astype(np.float64),
        h_idx=h_idx,
        category_cols=[str(x) for x in data["category_cols"].tolist()],
        cov_names=[str(x) for x in data["cov_names"].tolist()],
        dept_list=[str(x) for x in data["dept_list"].tolist()],
        B=data["B"].astype(np.float64),
        same_dept_edge=data["same_dept_edge"].astype(bool),
        house_trip_indices=house_trip_indices,
        LambdaB=data["LambdaB"].astype(np.float64),
        BtLam=data["BtLam"].astype(np.float64),
    )


def ensure_default_bundle(
    output_path: Path,
    n_trips: int = DEFAULT_N_TRIPS,
    n_households: int = DEFAULT_N_HOUSEHOLDS,
    q: int = DEFAULT_Q,
    seed: int = DEFAULT_SEED,
    omega_cross: float = 0.5,
) -> DataBundle:
    if output_path.exists():
        return load_bundle_npz(output_path)
    bundle = build_synthetic_bundle(
        n_trips=n_trips,
        n_households=n_households,
        q=q,
        seed=seed,
        omega_cross=omega_cross,
    )
    save_bundle_npz(bundle, output_path)
    return bundle
