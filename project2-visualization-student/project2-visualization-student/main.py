"""Run the Iris classifier pipeline and save the project figures."""

from pathlib import Path
import argparse

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from tasks import (
    plot_regions,
    plot_probabilities,
    plot_boundary_3d,
    plot_probability_3d,
    plot_boundary_probability_3d,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs"),
        help="Directory where the figures will be saved.",
    )
    parser.add_argument(
        "--completed",
        action="store_true",
        help="Return an error if any required plotting function is unfinished.",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    # Task 1: compare classifiers using petal length and petal width.
    iris = load_iris()
    X = iris.data[:, 2:4]
    y = iris.target

    train, val = train_test_split(
        np.arange(len(y)),
        test_size=0.3,
        stratify=y,
        random_state=42,
    )

    scaler = StandardScaler().fit(X[train])

    xx, yy = np.meshgrid(
        np.linspace(0.6, 7.3, 160),
        np.linspace(-0.1, 2.8, 120),
    )
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    todo = 0
    jobs = []

    classifiers = [
        ("logistic", LogisticRegression(max_iter=500)),
        ("forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]

    for name, model in classifiers:
        model.fit(scaler.transform(X[train]), y[train])

        scaled_grid = scaler.transform(grid)
        probabilities = model.predict_proba(scaled_grid)
        regions = model.classes_[probabilities.argmax(axis=1)].reshape(xx.shape)

        validation_accuracy = model.score(scaler.transform(X[val]), y[val])
        print(f"{name} validation accuracy: {validation_accuracy:.3f}")

        jobs.extend(
            [
                (
                    f"{name}_regions",
                    lambda ax, r=regions: plot_regions(ax, xx, yy, r, X, y),
                    "2d",
                ),
                (
                    f"{name}_probabilities",
                    lambda axes, p=probabilities: plot_probabilities(
                        axes,
                        xx,
                        yy,
                        p.reshape(*xx.shape, -1),
                        iris.target_names,
                    ),
                    "panels",
                ),
            ]
        )

    # Tasks 2 and 3: binary model for versicolor and virginica.
    mask = y > 0
    X3 = iris.data[mask][:, [1, 2, 3]]
    y3 = y[mask]

    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)

    jobs.extend(
        [
            (
                "boundary_3d",
                lambda ax: plot_boundary_3d(ax, model3, X3, y3),
                "3d",
            ),
            (
                "probability_3d",
                lambda ax: plot_probability_3d(ax, model3, X3, y3),
                "3d",
            ),
        ]
    )

    # Task 4 extension: combine the decision plane and probability probes.
    jobs.append(
        (
            "extension_boundary_probability_3d",
            lambda ax: plot_boundary_probability_3d(ax, model3, X3, y3),
            "3d",
        )
    )

    # Draw and save all six core figures plus the Task 4 extension.
    for name, draw, kind in jobs:
        if kind == "panels":
            fig, ax = plt.subplots(
                1, 3, figsize=(12, 4), layout="constrained"
            )
        elif kind == "3d":
            fig = plt.figure(figsize=(8, 6), layout="constrained")
            ax = fig.add_subplot(projection="3d")
        else:
            fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")

        try:
            draw(ax)
            output_path = args.out / f"{name}.png"
            fig.savefig(output_path, dpi=160)
            print(f"SAVED {output_path}")
        except NotImplementedError as exc:
            todo += 1
            print(f"TODO {name}: {exc}")
        finally:
            plt.close(fig)

    print(f"Unfinished plotting calls: {todo}")
    raise SystemExit(1 if args.completed and todo else 0)


if __name__ == "__main__":
    main()