"""Draw the schematic figures of the Concepts pages, from the package's exact examples.

Run: python docs/_scripts/figures.py [OUT], by default into docs/_figures. Each figure
is written in the light and the dark theme, as <name>-light.svg and <name>-dark.svg, in
fab.plot.style. The site's build runs it, so the figures always show the package as it
is, and rewrites a file only when its bytes change, so that Sphinx rebuilds a page only
when its figure changed.
"""

import functools
import io
import pathlib
import sys
import warnings

import numpy as np
from matplotlib import rc_context
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy import stats

import fabulous as fab
from fabulous._brand import FILL, THEMES

LEVEL = 0.9
LABEL = f"{LEVEL:.0%}"
# the credible interval kx ± z√v is the Waldo set with the constant cutoff z² = χ²₁(1 − α)
CREDIBLE_CUTOFF = stats.chi2.ppf(LEVEL, 1)
# one row of the page's column of text, in inches
WIDTH = 6.4


def figure(height):
    fig = Figure(figsize=(WIDTH, height), layout="constrained")
    return fig, fig.add_subplot()


def belt(c):
    # the Neyman belt of the Waldo statistic for a Gaussian mean: at each θ the x that the
    # test at θ accepts; the set of an observed x is the θ whose test accepts it
    model = fab.examples.GaussianMean(sigma=1.0, prior_scale=2.0)
    grid = fab.Grid.regular([-4, 4], 401)
    x = np.linspace(-6, 6, 481)
    with warnings.catch_warnings():
        # the belt's x reach past the drawn θ, so their sets are cut by the grid on purpose
        warnings.simplefilter("ignore", fab.GridWarning)
        accepted = model.confidence_sets(grid, x[:, None], LEVEL, statistic="waldo").mask[:, 0]
    x_obs = 1.2
    inside = model.confidence_sets(grid, [[x_obs]], LEVEL, statistic="waldo").points(0, LEVEL)[:, 0]
    lo, hi = inside.min(), inside.max()
    bottom = x[0]

    fig, ax = figure(3.6)
    ax.contourf(
        grid.points[:, 0], x, accepted, levels=[0.5, 1], colors=[c["frequentist"]], alpha=FILL
    )
    ax.contour(grid.points[:, 0], x, accepted, levels=[0.5], colors=[c["frequentist"]])
    ax.axhline(x_obs, color=c["ink"], lw=1.5)
    ax.vlines([lo, hi], bottom, x_obs, color=c["muted"], lw=1, ls=":")
    ax.plot(
        [lo, hi],
        [bottom, bottom],
        color=c["frequentist"],
        lw=5,
        solid_capstyle="butt",
        clip_on=False,
    )
    ax.annotate(
        "observed x",
        (-3.9, x_obs),
        xytext=(0, 4),
        textcoords="offset points",
        ha="left",
        va="bottom",
        color=c["ink"],
    )
    ax.annotate(
        "confidence set",
        ((lo + hi) / 2, bottom),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color=c["frequentist"],
    )
    ax.annotate("the x accepted\nat each θ", (-3.8, -3.6), color=c["frequentist"], ha="left")
    ax.set(xlim=(-4, 4), ylim=(x[0], x[-1]), xlabel="θ", ylabel="x")
    return fig


def pipeline(c):
    # the three steps and the diagnostics beside them; each arrow joins two boxes' edges
    fig = Figure(figsize=(WIDTH, 2.4))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(-0.2, 10.1), ylim=(0, 3.6))
    ax.set_axis_off()
    width, height = 1.9, 1.1
    boxes = {
        "simulations": (0.9, 2.7, "simulations\n(θᵢ, xᵢ)", c["muted"]),
        "statistic": (3.6, 2.7, "statistic\nλ(x; θ)", c["bayes"]),
        "calibration": (6.3, 2.7, "calibration\n" r"$\hat c_\alpha(\theta)$", c["frequentist"]),
        "sets": (9.0, 2.7, "confidence set\n" r"$R_\alpha(x)$", c["frequentist"]),
        "diagnostics": (6.3, 0.8, "diagnostics\nC(θ), power", c["muted"]),
    }
    patches = {}
    for name, (x, y, text, color) in boxes.items():
        patches[name] = ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - height / 2),
                width,
                height,
                boxstyle="round,pad=0.05",
                facecolor=to_rgba(color, FILL),
                edgecolor=color,
                lw=1.2,
            )
        )
        ax.text(x, y, text, ha="center", va="center", color=c["ink"], fontsize=10)
    for start, end in [
        ("simulations", "statistic"),
        ("statistic", "calibration"),
        ("calibration", "sets"),
        ("sets", "diagnostics"),
    ]:
        ax.add_patch(
            FancyArrowPatch(
                boxes[start][:2],
                boxes[end][:2],
                patchA=patches[start],
                patchB=patches[end],
                arrowstyle="-|>",
                mutation_scale=12,
                color=c["muted"],
                lw=1.2,
            )
        )
    return fig


@functools.cache
def calibration():
    # 20000 pairs make the learned critical value visibly close to the exact one; the
    # figure shows the first 2000, enough to see the cloud's shape
    model = fab.examples.Heteroscedastic()
    rng = np.random.default_rng(0)
    theta = model.prior.sample(20000, rng=rng)
    x = model.simulate(theta, rng=rng)
    statistic = fab.Statistic(model.evaluate)
    calibrator = fab.Calibrator(statistic, levels=[LEVEL], random_state=rng).fit(theta, x)
    grid = np.linspace(-5, 5, 201)[:, None]
    values = statistic.paired(theta, x)
    return (
        theta[:2000, 0],
        values[:2000],
        grid[:, 0],
        model.critical_value(grid, LEVEL),
        calibrator.critical_values(grid, LEVEL),
        np.quantile(values, 0.995),
    )


def critical_value(c):
    # calibration pairs and the critical value learned from them, beside the exact one
    theta, values, grid, exact, learned, top = calibration()
    fig, ax = figure(3.2)
    ax.scatter(theta, values, s=3, color=c["bayes"], alpha=0.5, lw=0, rasterized=True)
    ax.plot(grid, exact, color=c["frequentist"], ls="--", label=r"exact $c_\alpha(\theta)$")
    ax.plot(grid, learned, color=c["frequentist"], lw=2, label=r"learned $\hat c_\alpha(\theta)$")
    ax.set(xlim=(-5, 5), ylim=(0, top), xlabel="θ", ylabel="λ(xᵢ; θᵢ)")
    ax.legend(loc="upper center", frameon=False)
    return fig


def coverage(c):
    # coverage at each θ of a credible interval and of the Neyman set, for a Gaussian mean
    # with a prior that shrinks: both are sets of the Waldo statistic, the credible
    # interval with a constant cutoff and the Neyman set with the calibrated one, so the
    # credible interval covers on average over the prior, not at each θ
    model = fab.examples.GaussianMean(sigma=1.0, prior_scale=1.0)
    theta = np.linspace(-4, 4, 401)[:, None]
    law = model.law(theta, statistic="waldo")
    credible = law.cdf(np.full(len(theta), CREDIBLE_CUTOFF))
    neyman = law.cdf(model.critical_value(theta, LEVEL, statistic="waldo"))
    prior = np.exp(model.prior.log_prob(theta))

    fig, ax = figure(3.0)
    # the prior, scaled to a third of the axes, under the curves
    height = prior / prior.max() * 0.35
    ax.fill_between(theta[:, 0], 0, height, color=c["muted"], alpha=FILL, lw=0)
    ax.plot(theta[:, 0], height, color=c["muted"], lw=1)
    ax.annotate("prior", (0, 0.36), ha="center", va="bottom", color=c["muted"])
    ax.plot(theta[:, 0], credible, color=c["bayes"], lw=2, label="credible interval")
    ax.plot(
        theta[:, 0], neyman, color=c["frequentist"], lw=2, label="fabulous set (exact calibration)"
    )
    # the nominal level above the fabulous curve, which lies on it
    ax.axhline(LEVEL, color=c["nominal"], ls="--", lw=1, zorder=3, label="nominal level")
    ax.set(xlim=(-4, 4), ylim=(0, 1.02), xlabel="θ", ylabel="coverage C(θ)")
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.62), frameon=False)
    return fig


def credible_and_set(c):
    # for one observation, the posterior, its credible interval and the calibrated set
    model = fab.examples.GaussianMean(sigma=1.0, prior_scale=1.0)
    x_obs = np.array([[2.5]])
    grid = fab.Grid.regular([-2, 5], 701)
    density = np.exp(model.posterior.log_prob(grid.points, np.repeat(x_obs, len(grid.points), 0)))
    mean = model.posterior.mean(x_obs)[0, 0]
    half = np.sqrt(CREDIBLE_CUTOFF * model.posterior.cov(x_obs)[0, 0])
    exact = model.confidence_sets(grid, x_obs, LEVEL, statistic="log_posterior")
    inside = exact.points(0, LEVEL)[:, 0]

    fig, ax = figure(2.8)
    ax.fill_between(grid.points[:, 0], density, color=c["bayes"], alpha=FILL, lw=0)
    ax.plot(grid.points[:, 0], density, color=c["bayes"])
    top = density.max()
    for y, (a, b), color, text in [
        (-0.12 * top, (mean - half, mean + half), c["bayes"], f"{LABEL} credible interval"),
        (-0.28 * top, (inside.min(), inside.max()), c["frequentist"], f"{LABEL} confidence set"),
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
        # a fixed hash salt and no date make the bytes depend on the figure alone
        with rc_context(fab.plot.style(theme) | {"svg.hashsalt": "fabulous"}):
            for name, draw in FIGURES.items():
                buffer = io.BytesIO()
                draw(colors).savefig(
                    buffer, format="svg", transparent=True, metadata={"Date": None}
                )
                path = out / f"{name}-{theme}.svg"
                if not path.exists() or path.read_bytes() != buffer.getvalue():
                    path.write_bytes(buffer.getvalue())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parents[1] / "_figures")
