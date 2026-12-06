"""Draw the schematic figures of the Concepts pages, from the package's exact examples.

Run: python docs/_scripts/figures.py [OUT], by default into docs/_static/figures. Each
figure is written in the light and the dark theme, as <name>-light.svg and
<name>-dark.svg, in fab.plot.style. The site's build runs it, so the figures always
show the package as it is.
"""

import pathlib
import sys

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy import stats

import fabulous as fab
from fabulous._brand import FILL, THEMES

LEVEL = 0.9
# one row of the page's column of text, in inches
WIDTH = 6.4


def figure(height):
    fig = Figure(figsize=(WIDTH, height), layout="constrained")
    return fig, fig.add_subplot()


def belt(c):
    # the Neyman belt of the Waldo statistic for a Gaussian mean: at each θ the x that the
    # test at θ accepts; the set of an observed x is the θ whose acceptance holds it
    model = fab.examples.GaussianMean(sigma=1.0, prior_scale=2.0)
    theta = np.linspace(-4, 4, 401)
    half = np.sqrt(model.variance * model.critical_value(theta[:, None], LEVEL, statistic="waldo"))
    lower, upper = (theta - half) / model.shrinkage, (theta + half) / model.shrinkage
    x_obs = 1.2
    inside = (lower <= x_obs) & (x_obs <= upper)
    lo, hi = theta[inside].min(), theta[inside].max()

    fig, ax = figure(3.6)
    ax.fill_between(theta, lower, upper, color=c["frequentist"], alpha=FILL, lw=0)
    ax.plot(theta, lower, theta, upper, color=c["frequentist"])
    ax.axhline(x_obs, color=c["bayes"], lw=1.5)
    ax.vlines([lo, hi], -6, x_obs, color=c["muted"], lw=1, ls=":")
    ax.plot([lo, hi], [-6, -6], color=c["frequentist"], lw=5, solid_capstyle="butt", clip_on=False)
    ax.annotate(
        "observed x",
        (-3.9, x_obs),
        xytext=(0, 4),
        textcoords="offset points",
        ha="left",
        va="bottom",
        color=c["bayes"],
    )
    ax.annotate(
        "confidence set",
        ((lo + hi) / 2, -6),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color=c["frequentist"],
    )
    ax.annotate("the x accepted\nat each θ", (-3.8, -3.6), color=c["frequentist"], ha="left")
    ax.set(xlim=(-4, 4), ylim=(-6, 6), xlabel="θ", ylabel="x")
    return fig


def pipeline(c):
    # the three steps and the diagnostics beside them
    fig = Figure(figsize=(WIDTH, 2.4))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(-0.2, 10.1), ylim=(0, 3.6))
    ax.set_axis_off()
    boxes = [
        (0.9, 2.7, "simulations\n(θᵢ, xᵢ)", c["muted"]),
        (3.6, 2.7, "statistic\nλ(x; θ)", c["bayes"]),
        (6.3, 2.7, "calibration\n" r"$\hat c_\alpha(\theta)$", c["frequentist"]),
        (9.0, 2.7, "confidence set\n" r"$R_\alpha(x)$", c["frequentist"]),
        (6.3, 0.8, "diagnostics\nC(θ), power", c["muted"]),
    ]
    for x, y, text, color in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.95, y - 0.55),
                1.9,
                1.1,
                boxstyle="round,pad=0.05",
                facecolor=color,
                alpha=FILL,
                edgecolor="none",
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.95, y - 0.55),
                1.9,
                1.1,
                boxstyle="round,pad=0.05",
                facecolor="none",
                edgecolor=color,
                lw=1.2,
            )
        )
        ax.text(x, y, text, ha="center", va="center", color=c["ink"], fontsize=10)
    for start, end in [
        ((1.9, 2.7), (2.6, 2.7)),
        ((4.6, 2.7), (5.3, 2.7)),
        ((7.3, 2.7), (8.0, 2.7)),
        ((9.0, 2.1), (7.3, 1.0)),
    ]:
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=12, color=c["muted"], lw=1.2
            )
        )
    return fig


def critical_value(c):
    # calibration pairs and the critical value learned from them, beside the exact one
    model = fab.examples.Heteroscedastic()
    rng = np.random.default_rng(0)
    theta = model.prior.sample(20000, rng=rng)
    x = model.simulate(theta, rng=rng)
    statistic = fab.Statistic(model.evaluate)
    calibrator = fab.Calibrator(statistic, levels=[LEVEL]).fit(theta, x, rng=rng)
    grid = np.linspace(-5, 5, 201)[:, None]
    values = statistic.paired(x, theta)

    fig, ax = figure(3.2)
    ax.scatter(theta[:2000, 0], values[:2000], s=3, color=c["muted"], alpha=0.5, lw=0)
    ax.plot(
        grid[:, 0],
        model.critical_value(grid, LEVEL),
        color=c["ink"],
        ls="--",
        label=r"exact $c_\alpha(\theta)$",
    )
    ax.plot(
        grid[:, 0],
        calibrator.critical_values(grid, LEVEL),
        color=c["frequentist"],
        lw=2,
        label=r"learned $\hat c_\alpha(\theta)$",
    )
    ax.set(xlim=(-5, 5), ylim=(0, np.quantile(values, 0.995)), xlabel="θ", ylabel="λ(xᵢ; θᵢ)")
    ax.legend(loc="upper center", frameon=False)
    return fig


def coverage(c):
    # coverage at each θ of a credible interval and of the Neyman set, for a Gaussian mean
    # with a prior that shrinks: the credible interval covers on average over the prior,
    # not at each θ
    model = fab.examples.GaussianMean(sigma=1.0, prior_scale=1.0)
    k, v, sigma = model.shrinkage, model.variance, model.sigma
    theta = np.linspace(-4, 4, 401)
    z = stats.norm.ppf((1 + LEVEL) / 2)
    # kX − θ ~ N((k − 1)θ, k²σ²), and the interval kx ± z√v covers θ when |kx − θ| ≤ z√v
    shift, scale = (k - 1) * theta, k * sigma
    credible = stats.norm.cdf((z * np.sqrt(v) - shift) / scale) - stats.norm.cdf(
        (-z * np.sqrt(v) - shift) / scale
    )
    prior = stats.norm.pdf(theta, scale=model.prior_scale)

    fig, ax = figure(3.0)
    ax.fill_between(theta, 0, prior / prior.max() * 0.35, color=c["muted"], alpha=FILL, lw=0)
    ax.annotate("prior", (0, 0.36), ha="center", va="bottom", color=c["muted"])
    ax.axhline(LEVEL, color=c["nominal"], ls="--", lw=1)
    ax.plot(theta, credible, color=c["bayes"], lw=2, label="credible interval")
    ax.plot(
        theta,
        np.full_like(theta, LEVEL),
        color=c["frequentist"],
        lw=2,
        label="fabulous set (exact calibration)",
    )
    ax.set(xlim=(-4, 4), ylim=(0, 1.02), xlabel="θ", ylabel="coverage C(θ)")
    ax.legend(loc="lower center", frameon=False)
    return fig


def credible_and_set(c):
    # for one observation, the posterior, its credible interval and the calibrated set
    model = fab.examples.GaussianMean(sigma=1.0, prior_scale=1.0)
    x_obs = np.array([[2.5]])
    grid = fab.Grid.regular([-2, 5], 701)
    density = np.exp(model.posterior.log_prob(grid.points, np.repeat(x_obs, len(grid.points), 0)))
    mean, half = (
        model.shrinkage * x_obs[0, 0],
        stats.norm.ppf((1 + LEVEL) / 2) * np.sqrt(model.variance),
    )
    inside = grid.points[model.confidence_sets(x_obs, grid, LEVEL, statistic="log_posterior")[0], 0]
    lo, hi = inside.min(), inside.max()

    fig, ax = figure(2.8)
    ax.fill_between(grid.points[:, 0], density, color=c["bayes"], alpha=FILL, lw=0)
    ax.plot(grid.points[:, 0], density, color=c["bayes"])
    top = density.max()
    for y, (a, b), color, text in [
        (-0.12 * top, (mean - half, mean + half), c["bayes"], "90% credible interval"),
        (-0.28 * top, (lo, hi), c["frequentist"], "90% confidence set"),
    ]:
        ax.plot([a, b], [y, y], color=color, lw=4, solid_capstyle="butt")
        ax.annotate(
            text, (b, y), xytext=(6, 0), textcoords="offset points", va="center", color=color
        )
    ax.axvline(x_obs[0, 0], color=c["muted"], ls=":", lw=1)
    ax.set(xlim=(-2, 5), ylim=(-0.36 * top, 1.1 * top), xlabel="θ", yticks=[])
    ax.spines["left"].set_visible(False)
    return fig


FIGURES = {
    "belt": belt,
    "pipeline": pipeline,
    "critical-value": critical_value,
    "coverage": coverage,
    "credible-and-set": credible_and_set,
}


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for theme, colors in THEMES.items():
        with rc_context(fab.plot.style(theme) | {"svg.hashsalt": "fabulous"}):
            for name, draw in FIGURES.items():
                draw(colors).savefig(
                    out / f"{name}-{theme}.svg", transparent=True, metadata={"Date": None}
                )


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parents[1] / "_static/figures"
    )
