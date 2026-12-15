import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
full_width = 7.04
half_width = full_width/2

# Define function to add labels
def add_label(ax, text, textx=0.0):
    pos = ax.get_position()
    ax.text(-0.75*pos.x1 + textx, 1.05, text, transform=ax.transAxes, fontsize=16,
    fontname='Arial', verticalalignment='top')


def create_a_panel(panel_gs, nrows=1, ncols=1, hspace=None, height_ratios=None,
                   wspace=None, width_ratios=None, label=None, textx=0.0):
    # Panel with nrows x ncols subplots
    first_panel_gs = GridSpecFromSubplotSpec(nrows, ncols, subplot_spec=panel_gs,
        hspace=hspace, height_ratios=height_ratios, wspace=wspace, width_ratios=width_ratios)
    ax = []
    for ii in range(nrows):
        for jj in range(ncols):
            ax.append(plt.subplot(first_panel_gs[ii, jj]))
    if label is not None:
        add_label(ax[0], label, textx=textx)
    return ax


def make_figure_grid4a(width_in_inches=7.08, height_in_inches=3.54, nrows=2, ncols=5):
    # Step 1: Initialize your main figure with the specified dimensions
    fig = plt.figure(figsize=(width_in_inches, height_in_inches))
    left, right, top, bottom = (0.1, 0.98, 0.95, 0.15)

    # Step 2: Define the panels using GridSpec
    main_gs = GridSpec(nrows, ncols, width_ratios=[1, 1, 1, 1, 1], hspace=0.5,
                wspace=1, left=left, right=right, top=top, bottom=bottom)

    inner_gs = GridSpecFromSubplotSpec(3, 1, subplot_spec=main_gs[:, :2],
                                       hspace=0.6)

    # First row
    ax1 = create_a_panel(inner_gs[0], nrows=1, ncols=1, label='A', hspace=0.6, textx=-0.03)
    ax4 = create_a_panel(inner_gs[1:], nrows=2, ncols=2, label='D', hspace=0.6, textx=-0.58)
    ax2 = create_a_panel(main_gs[0, 2:4], nrows=1, ncols=1, label='B', textx=0.29)
    ax3 = create_a_panel(main_gs[0, -1], nrows=1, ncols=1, label='C', textx=-0.1)
    ax5 = create_a_panel(main_gs[1, 2:4], nrows=1, ncols=1, label='E', textx=0.29)

    return fig, ax1, ax2, ax3, ax4, ax5


def make_figure_grid(width_in_inches=7.08, height_in_inches=3.54, nrows=2, ncols=5):
    # Step 1: Initialize your main figure with the specified dimensions
    fig = plt.figure(figsize=(width_in_inches, height_in_inches))
    left, right, top, bottom = (0.1, 0.98, 0.95, 0.15)

    # Step 2: Define the panels using GridSpec
    main_gs = GridSpec(nrows, ncols, width_ratios=[1, 1, 1, 1, 1], hspace=0.5,
                wspace=1, left=left, right=right, top=top, bottom=bottom)

    inner_gs = GridSpecFromSubplotSpec(3, 1, subplot_spec=main_gs[:, :2],
                                       hspace=0.6)

    # First row
    ax1 = create_a_panel(inner_gs[0], nrows=1, ncols=1, label='A', hspace=0.6, textx=-0.03)
    ax4 = create_a_panel(inner_gs[1:], nrows=2, ncols=2, label='D', hspace=0.6, textx=-0.58)
    ax2 = create_a_panel(main_gs[0, 2:4], nrows=1, ncols=1, label='B', textx=0.29)
    ax3 = create_a_panel(main_gs[0, -1], nrows=1, ncols=1, label='C', textx=-0.1)
    ax5 = create_a_panel(main_gs[1, 2:4], nrows=1, ncols=1, label='E', textx=0.29)

    return fig, ax1, ax2, ax3, ax4, ax5


def make_figure_grid_grad_consistency(width_in_inches=full_width, height_in_inches=3.54,
                                      nrows=3, ncols=5, wspace=0.1, hspace=0.1):
    # Step 1: Initialize your main figure with the specified dimensions
    fig = plt.figure(figsize=(width_in_inches, height_in_inches))
    left, right, top, bottom = (0.1, 0.98, 0.95, 0.15)

    # Step 2: Define the panels using GridSpec
    main_gs = GridSpec(1, 1, width_ratios=[1],
                left=left, right=right, top=top, bottom=bottom)

    # First row
    ax = create_a_panel(main_gs[:,:], nrows=nrows, ncols=ncols, wspace=wspace, hspace=hspace)
    return fig, ax


if __name__ == '__main__':
    fig, ax = make_figure_grid_grad_consistency()
    print(len(ax))
    plt.show()