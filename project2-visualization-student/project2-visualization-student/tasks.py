"""Matplotlib visualizations for the Iris classifier project."""

import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# Iris target IDs: 0=setosa, 1=versicolor, 2=virginica.
_SPECIES = {
    0: ("setosa", "#2878B5"),
    1: ("versicolor", "#E07A24"),
    2: ("virginica", "#248A63"),
}
_REGION_COLORS = ["#DCEAF5", "#F8E7D6", "#DDEEE5"]


def _species_name(label):
    return _SPECIES.get(int(label), (f"class {label}", "#555555"))[0]


def _species_color(label):
    return _SPECIES.get(int(label), ("", "#555555"))[1]


def _binary_legend_handles(include_plane=False):
    handles = [
        Line2D(
            [], [],
            marker="o",
            linestyle="",
            markerfacecolor=_species_color(label),
            markeredgecolor="black",
            markersize=7,
            label=_species_name(label),
        )
        for label in (1, 2)
    ]
    if include_plane:
        handles.append(
            Patch(facecolor="#777777", alpha=0.35, label="P(virginica) = 0.5")
        )
    return handles


def _set_3d_labels(ax):
    ax.set_xlabel("Sepal width x₂ (cm)", labelpad=8)
    ax.set_ylabel("Petal length x₃ (cm)", labelpad=8)
    ax.set_zlabel("Petal width x₄ (cm)", labelpad=8)


def _feature_limits(X, padding=0.06):
    """Return padded plotting limits for each feature."""
    X = np.asarray(X, dtype=float)
    low = X.min(axis=0)
    high = X.max(axis=0)
    span = np.maximum(high - low, 0.2)
    return low - padding * span, high + padding * span


def _make_probe_grid(X, steps=(11, 15, 11)):
    """Create an evenly spaced 3D grid covering the observed samples."""
    low, high = _feature_limits(X, padding=0.04)
    axes = [
        np.linspace(low[i], high[i], steps[i])
        for i in range(3)
    ]
    mesh = np.meshgrid(*axes, indexing="ij")
    probes = np.column_stack([part.ravel() for part in mesh])
    return probes, low, high


def _virginica_probability(model, probes):
    """Read P(virginica) using the model's class order."""
    classes = np.asarray(model.classes_)
    matches = np.flatnonzero(classes == 2)
    if len(matches) != 1:
        raise ValueError(
            "The binary model must include Iris target 2 (virginica)."
        )
    return model.predict_proba(probes)[:, matches[0]]


def plot_regions(ax, xx, yy, region, X, y):
    """Draw 2D predicted regions and the observed Iris samples."""
    ax.contourf(
        xx,
        yy,
        region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=ListedColormap(_REGION_COLORS),
        alpha=0.9,
        antialiased=True,
    )

    for label in (0, 1, 2):
        mask = np.asarray(y) == label
        if np.any(mask):
            ax.scatter(
                X[mask, 0],
                X[mask, 1],
                color=_species_color(label),
                edgecolor="white",
                linewidth=0.7,
                s=42,
                label=_species_name(label),
                zorder=3,
            )

    ax.set_xlabel("Petal length x₃ (cm)")
    ax.set_ylabel("Petal width x₄ (cm)")
    ax.set_title("Predicted class regions")
    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))
    ax.grid(alpha=0.18)
    ax.legend(title="Observed species", loc="upper left", framealpha=0.95)


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one probability map per class, all on a shared 0–1 scale."""
    axes = np.asarray(axes, dtype=object).ravel()
    probabilities = np.asarray(probabilities, dtype=float)

    if probabilities.shape[:2] != xx.shape:
        raise ValueError(
            "probabilities must have shape (*xx.shape, number_of_classes)."
        )
    if probabilities.shape[2] != len(axes):
        raise ValueError("Provide exactly one axis for each probability class.")
    if len(class_names) != len(axes):
        raise ValueError("class_names must match the number of axes.")

    levels = np.linspace(0.0, 1.0, 21)
    norm = Normalize(vmin=0.0, vmax=1.0)

    for index, (ax, class_name) in enumerate(zip(axes, class_names)):
        image = ax.contourf(
            xx,
            yy,
            probabilities[:, :, index],
            levels=levels,
            cmap="viridis",
            norm=norm,
            extend="neither",
        )
        ax.figure.colorbar(image, ax=ax, label="Probability", ticks=np.linspace(0, 1, 6))
        ax.set_title(f"P({class_name})")
        ax.set_xlabel("Petal length x₃ (cm)")
        ax.set_ylabel("Petal width x₄ (cm)")
        ax.set_xlim(float(xx.min()), float(xx.max()))
        ax.set_ylim(float(yy.min()), float(yy.max()))


def plot_boundary_3d(ax, model, X, y):
    """Draw the observed flowers and the binary model's 0.5 decision plane."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("X must have three columns: x₂, x₃, and x₄.")
    if len(model.classes_) != 2:
        raise ValueError("plot_boundary_3d expects a binary classifier.")

    low, high = _feature_limits(X)
    coef = np.asarray(model.coef_, dtype=float).reshape(-1)
    intercept = float(np.asarray(model.intercept_).reshape(-1)[0])

    # Solve the plane for the feature with the largest coefficient. This
    # avoids dividing by a coefficient that is close to zero.
    solved_axis = int(np.argmax(np.abs(coef)))
    if np.isclose(coef[solved_axis], 0.0):
        raise ValueError("Cannot determine a decision plane from zero coefficients.")

    other_axes = [i for i in range(3) if i != solved_axis]
    u, v = np.meshgrid(
        np.linspace(low[other_axes[0]], high[other_axes[0]], 35),
        np.linspace(low[other_axes[1]], high[other_axes[1]], 35),
    )

    coordinates = [None, None, None]
    coordinates[other_axes[0]] = u
    coordinates[other_axes[1]] = v

    solved = -(
        coef[other_axes[0]] * u
        + coef[other_axes[1]] * v
        + intercept
    ) / coef[solved_axis]

    # Keep the plane within the observed feature range.
    coordinates[solved_axis] = np.where(
        (solved >= low[solved_axis]) & (solved <= high[solved_axis]),
        solved,
        np.nan,
    )

    ax.plot_surface(
        coordinates[0],
        coordinates[1],
        coordinates[2],
        color="#777777",
        alpha=0.35,
        linewidth=0,
        shade=False,
    )

    for label in (1, 2):
        mask = y == label
        if np.any(mask):
            ax.scatter(
                X[mask, 0],
                X[mask, 1],
                X[mask, 2],
                color=_species_color(label),
                edgecolor="black",
                linewidth=0.35,
                s=34,
                depthshade=False,
            )

    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_zlim(low[2], high[2])
    _set_3d_labels(ax)
    ax.set_title("Binary decision boundary")
    ax.view_init(elev=25, azim=-55)
    ax.legend(
        handles=_binary_legend_handles(include_plane=True),
        loc="upper left",
    )


def plot_probability_3d(ax, model, X, y):
    """Color a 3D grid of probes by P(virginica), with observed flowers."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    probes, low, high = _make_probe_grid(X, steps=(11, 15, 11))
    probabilities = _virginica_probability(model, probes)

    points = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=probabilities,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=15,
        alpha=0.22,
        linewidths=0,
        depthshade=False,
    )

    for label in (1, 2):
        mask = y == label
        if np.any(mask):
            ax.scatter(
                X[mask, 0],
                X[mask, 1],
                X[mask, 2],
                color=_species_color(label),
                edgecolor="black",
                linewidth=0.4,
                s=35,
                depthshade=False,
            )

    colorbar = ax.figure.colorbar(points, ax=ax, shrink=0.68, pad=0.12)
    colorbar.set_label("P(virginica)")
    colorbar.set_ticks(np.linspace(0.0, 1.0, 6))

    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_zlim(low[2], high[2])
    _set_3d_labels(ax)
    ax.set_title("Virginica probability at 3D probes")
    ax.view_init(elev=25, azim=-55)
    ax.legend(handles=_binary_legend_handles(), loc="upper left")


def plot_boundary_probability_3d(ax, model, X, y):
    """Task 4 extension: combine the 0.5 plane and colored probability probes."""
    X = np.asarray(X, dtype=float)

    # Draw the fitted boundary and observed samples first.
    plot_boundary_3d(ax, model, X, y)

    # A smaller grid keeps the combined view readable.
    probes, _, _ = _make_probe_grid(X, steps=(7, 9, 7))
    probabilities = _virginica_probability(model, probes)

    points = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=probabilities,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=22,
        alpha=0.2,
        linewidths=0,
        depthshade=False,
    )

    colorbar = ax.figure.colorbar(points, ax=ax, shrink=0.68, pad=0.12)
    colorbar.set_label("P(virginica)")
    colorbar.set_ticks(np.linspace(0.0, 1.0, 6))
    ax.set_title("Extension: boundary and probability probes")