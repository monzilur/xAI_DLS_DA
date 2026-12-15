"""
Functions for improving the visual appearance of matplotlib's plots.
"""

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import Divider, Size
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.colors as mcolors

font_size = 10
line_width = 1.5
plt.rcParams.update({'font.family':'Arial', 'font.weight':'bold', 'xtick.labelsize':font_size,
                     'ytick.labelsize':font_size})
fontdict_axis_label = {
    'fontfamily': 'Arial',
    'fontweight': 'bold',
    'fontsize': font_size
}
fontdict_title = {
    'fontfamily': 'Arial',
    'fontweight': 'bold',
    'fontsize': font_size
}


def x_axis_only(axis=None):
    if axis is None:
        axis = plt.gca()
    axis.get_yaxis().set_visible(False)
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)
    axis.spines['left'].set_visible(False)
    # change all spines
    for which_axis in ['top', 'bottom', 'left', 'right']:
        axis.spines[which_axis].set_linewidth(line_width)
    axis.tick_params(width=2, length=5)


def y_axis_only(axis=None):
    if axis is None:
        axis = plt.gca()
    axis.get_xaxis().set_visible(False)
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)
    axis.spines['bottom'].set_visible(False)
    # change all spines
    for which_axis in ['top', 'bottom', 'left', 'right']:
        axis.spines[which_axis].set_linewidth(line_width)
    axis.tick_params(width=2, length=5)


def no_box(axis=None):
    if axis is None:
        axis = plt.gca()
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)

    # change all spines
    for which_axis in ['top', 'bottom', 'left', 'right']:
        axis.spines[which_axis].set_linewidth(line_width)
    axis.tick_params(width=2, length=5)


def toggle_xaxis(ax=None):
    def set_true_or_false(ax1, value=True):
        ax1.spines['bottom'].set_visible(value)
        ax1.xaxis.set_visible(value)

    def toggle(ax1):
        if ax1.xaxis.get_visible():
            set_true_or_false(ax1, False)
        else:
            set_true_or_false(ax1, True)

    if type(ax) is list:
        for ax_single in ax:
            toggle(ax_single)
    else:
        toggle(ax)


def no_box_yaxis_above(axis=None):
    if axis is None:
        axis = plt.gca()
    axis.spines['top'].set_visible(True)
    axis.spines['bottom'].set_visible(False)
    axis.spines['right'].set_visible(False)
    axis.xaxis.set_ticks_position("top")
    # change all spines
    for which_axis in ['top', 'bottom', 'left', 'right']:
        axis.spines[which_axis].set_linewidth(line_width)
    axis.tick_params(width=2, length=5)
    axis.xaxis.set_label_position('top')


colors = {
    'green'  : [0.000, 0.639, 0.408],
    'blue'   : [0.000, 0.525, 0.749],
    'red'    : [0.769, 0.008, 0.137],
    'yellow' : [1.000, 0.827, 0.000],
    'purple' : [0.549, 0.000, 0.749],
    'orange' : [1.000, 0.502, 0.000],
    'pink'   : [0.945, 0.569, 0.608],
    'black'  : [0.000, 0.000, 0.000],
    'white'  : [1.000, 1.000, 1.000],
    'gray'   : [0.500, 0.500, 0.500],
}


def xlabel(label, axis=None):
    if axis is None:
        plt.xlabel(label, fontdict=fontdict_axis_label)
    else:
        axis = list(axis)
        for ax in axis:
            ax.set_xlabel(label, fontdict=fontdict_axis_label)


def ylabel(label, axis=None):
    if axis is None:
        plt.ylabel(label, fontdict=fontdict_axis_label)
    else:
        axis = list(axis)
        for ax in axis:
            ax.set_ylabel(label, fontdict=fontdict_axis_label)


def title(label, axis=None):
    if axis is None:
        plt.title(label, fontdict=fontdict_title)
    else:
        axis.set_title(label, fontdict=fontdict_title)


color_list = [colors['blue'], colors['red'], colors['green'], colors['orange'], colors['purple'], colors['yellow'], colors['pink'], colors['gray']]


def legend(label=None, axis=None, frameon=False, ncol=2, loc=(0, 1)):
    if axis is not None:
        plt.sca(axis)
    if label is not None:
        plt.legend(label, fontsize=font_size, frameon=frameon, ncol=ncol, loc=loc)
    else:
        plt.legend(fontsize=font_size, frameon=frameon, ncol=ncol, loc=loc)


def figure_with_specified_size(
        page_size: tuple,
        lower_left_corner_location: tuple,
        width_and_height_of_axes: tuple
):
    fig = plt.figure(figsize=page_size)
    h = [Size.Fixed(lower_left_corner_location[0]), Size.Fixed(lower_left_corner_location[0] + width_and_height_of_axes[0])]
    v = [Size.Fixed(lower_left_corner_location[1]), Size.Fixed(lower_left_corner_location[1] + width_and_height_of_axes[1])]
    divider = Divider(fig, (0, 0, 1, 1), h, v, aspect=False)
    # The width and height of the rectangle are ignored.

    ax = fig.add_axes(divider.get_position(), axes_locator=divider.new_locator(nx=1, ny=1))

    return fig, ax


def plot_with_sem(x, y, color=None, fillcolor=None, ax=None, label=None):
    if fillcolor is None and color is not None:
        fillcolor = lighten_color(color)
    if ax is not None:
        plt.sca(ax)
    sem = np.std(y, 1)/np.sqrt(y.shape[1])
    y_mean = np.mean(y, 1)
    plt.fill_between(x, y_mean - sem, y_mean + sem, color=fillcolor)
    plt.plot(x, y_mean, color=color, label=label, linewidth=line_width)


def get_rid_of_ticks(ax):
    _ = plt.setp(ax[:, 1:], yticklabels=[])
    _ = plt.setp(ax[:-1, :], xticklabels=[])


def scatter_with_linefit(XX, YY, color='black', line_color='red', markersize=5, label=None):
    mask = ~np.isnan(XX) & ~np.isnan(YY)
    XX = XX[mask]
    YY = YY[mask]
    plt.plot(XX, YY, '.', color=color, markersize=markersize)
    # Fit line using Linear Regression
    model = LinearRegression()
    model.fit(XX.reshape(-1, 1), YY.reshape(-1, 1))
    # Predict values for the fit line
    X = np.linspace(np.min(XX), np.max(XX), 50)
    Y_pred = model.predict(X.reshape(-1, 1))
    # Plot the line
    plt.plot(X, Y_pred, color=line_color, label=label)


def lighten_color(color: str, factor: float = 0.7) -> str:
    """
    Lighten the given color by a specified factor.

    :param color: The color to lighten in hex format (e.g., "#RRGGBB").
    :param factor: The factor to lighten the color by. Default is 0.3.
                   The factor should be between 0 (no change) and 1 (fully white).
    :return: The lightened color in hex format.
    """
    if not (color.startswith('#') and len(color) == 7):
        if color[:3]=='tab':
            color = mcolors.to_hex(mcolors.TABLEAU_COLORS[color])
        else:
            color = mcolors.to_hex(mcolors.CSS4_COLORS[color])

    # Parse the hex color
    r = int(color[1:3], 16)
    g = int(color[3:5], 16)
    b = int(color[5:7], 16)

    # Lighten color by the factor
    new_r = int(r + (255 - r) * factor)
    new_g = int(g + (255 - g) * factor)
    new_b = int(b + (255 - b) * factor)

    # Clamp values to [0, 255]
    new_r = min(255, max(0, new_r))
    new_g = min(255, max(0, new_g))
    new_b = min(255, max(0, new_b))

    # Format and return the new color as hex
    return f"#{new_r:02x}{new_g:02x}{new_b:02x}"