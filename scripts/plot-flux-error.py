"""Plot per-launch scalar-flux errors from the demo's tab-separated comparison."""

import argparse
from math import ceil

from matplotlib import use as mpl_use, rcParams

mpl_use("Agg")
rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42
rcParams["pdf.use14corefonts"] = False

import pandas as pd
from plotnine import (aes, element_blank, element_text, geom_line, geom_point,
                      ggplot, labs, scale_x_continuous, scale_y_continuous,
                      theme, theme_seaborn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="compare.txt")
    parser.add_argument("--output", default="replay/trajectory", help="output file stem")
    args = parser.parse_args()
    data = pd.read_csv(args.input, sep="\t", dtype={"record_id": str})
    if data.empty:
        parser.error("no replay results to plot")
    if "cycle" not in data:  # Older one-cycle tables.
        data["cycle"] = 0
    data["trajectory"] = data.groupby(["cycle", "repeat"]).ngroup()
    color = {"color": "#0077BB"}
    if data.cycle.nunique() > 1:
        color = {"mapping": aes(color="factor(cycle)")}
    launches = sorted(data.launch.unique())
    ticks = launches[::ceil(len(launches) / 20)]
    plot = (
        ggplot(data, aes("launch", "relative_l2", group="trajectory"))
        + geom_line(**color)
        + geom_point(size=3, **color)
        + scale_x_continuous(breaks=ticks)
        + scale_y_continuous(labels=lambda values: [f"{v:g}" for v in values])
        + labs(x="CycleTrackingKernel launch", y="Scalar flux relative L2 error", color="Cycle")
        + theme_seaborn(style="whitegrid")
        + theme(axis_text=element_text(size=16), axis_title=element_text(size=20),
                axis_ticks=element_blank(), panel_grid=element_blank(), figure_size=(11, 5))
    )
    for extension in ("png", "pdf"):
        plot.save(f"{args.output}.{extension}", dpi=300, bbox_inches="tight", verbose=False)


if __name__ == "__main__":
    main()
