import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from pathlib import Path


# ============================================================
# 颜色、标记与线型
# ============================================================

PURPLE = '#7B1FA2'
GREEN = '#2E7D32'
ORANGE = '#D55E00'
BLUE = '#1565C0'

COLORS = {
    'OA': PURPLE,
    'AA': GREEN,
    'KAPPA': ORANGE
}

MARKERS = {
    'OA': 'o',
    'AA': '^',
    'KAPPA': 's'
}

LINESTYLES = {
    'OA': '-',
    'AA': '-',
    'KAPPA': '--'
}


# ============================================================
# 参数敏感性实验数据
# ============================================================

panels = [
    dict(
        title=r'(a) CD loss weight $\lambda_{\mathrm{CD}}$',
        labels=['0.1', '0.25', '0.5', '1.0', '5.0', '7.5'],
        best=2,
        ylims=(68, 92),
        yticks=[68, 72, 76, 80, 84, 88, 92],

        values={
            'OA': np.array([
                85.61, 85.76, 86.08, 85.82, 85.70, 82.12
            ]),
            'AA': np.array([
                87.29, 87.57, 87.83, 87.55, 86.99, 83.54
            ]),
            'KAPPA': np.array([
                81.44, 81.62, 82.00, 81.69, 81.51, 77.24
            ]),
        },

        low={
            'OA': np.array([
                85.00, 85.07, 85.40, 85.11, 85.05, 74.51
            ]),
            'AA': np.array([
                86.19, 86.54, 86.76, 86.58, 85.94, 76.47
            ]),
            'KAPPA': np.array([
                80.65, 80.72, 81.10, 80.76, 80.62, 68.17
            ]),
        },

        high={
            'OA': np.array([
                86.22, 86.45, 86.76, 86.53, 86.35, 89.73
            ]),
            'AA': np.array([
                88.39, 88.60, 88.90, 88.52, 88.04, 90.61
            ]),
            'KAPPA': np.array([
                82.23, 82.51, 82.91, 82.62, 82.39, 86.31
            ]),
        },
    ),

    dict(
        title=r'(b) DT loss weight $\lambda_{\mathrm{DT}}$',
        labels=['0.01', '0.1', '0.5', '1', '10', '30'],
        best=1,
        # The complete confidence-band range is 74.18--88.96.  Use one
        # continuous axis so the KAPPA drop at lambda_DT=30 is not clipped.
        ylims=(74.0, 90.0),
        yticks=[74.0, 76.0, 78.0, 80.0, 82.0, 84.0, 86.0, 88.0, 90.0],

        values={
            'OA': np.array([
                85.96, 86.05, 85.82, 85.89, 85.89, 83.16
            ]),
            'AA': np.array([
                87.48, 87.71, 87.55, 87.63, 87.38, 84.92
            ]),
            'KAPPA': np.array([
                81.85, 81.96, 81.69, 81.77, 81.79, 78.48
            ]),
        },

        low={
            'OA': np.array([
                85.21, 85.28, 85.11, 85.06, 85.23, 79.58
            ]),
            'AA': np.array([
                86.29, 86.46, 86.58, 86.45, 86.54, 81.93
            ]),
            'KAPPA': np.array([
                80.83, 80.93, 80.76, 80.68, 80.94, 74.18
            ]),
        },

        high={
            'OA': np.array([
                86.71, 86.82, 86.53, 86.72, 86.55, 86.74
            ]),
            'AA': np.array([
                88.67, 88.96, 88.52, 88.81, 88.22, 87.91
            ]),
            'KAPPA': np.array([
                82.86, 83.00, 82.62, 82.85, 82.63, 82.78
            ]),
        },
    ),


]


# ============================================================
# Matplotlib 全局样式
# ============================================================

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.edgecolor': '#666666',
    'axes.linewidth': 1.0,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 10,
})


# ============================================================
# 坐标轴样式
# ============================================================

def style_axis(ax):
    """设置网格、刻度和坐标轴边框样式。"""

    ax.grid(
        True,
        which='major',
        axis='both',
        linestyle='--',
        linewidth=1.1,
        color='#B0B0B0',
        alpha=0.7
    )

    ax.set_axisbelow(True)

    ax.tick_params(
        direction='out',
        length=3.5,
        width=0.9,
        colors='#333333'
    )

    for spine in ax.spines.values():
        spine.set_color('#666666')
        spine.set_linewidth(1.0)


# ============================================================
# 绘制曲线和阴影
# ============================================================

def draw_series(ax, panel, x):
    """绘制OA、AA和KAPPA曲线及其误差阴影。"""

    for name in ['OA', 'AA', 'KAPPA']:

        ax.fill_between(
            x,
            panel['low'][name],
            panel['high'][name],
            color=COLORS[name],
            alpha=0.12,
            linewidth=0,
            zorder=1
        )

        ax.plot(
            x,
            panel['values'][name],
            color=COLORS[name],
            marker=MARKERS[name],
            linestyle=LINESTYLES[name],
            linewidth=2.2,
            markersize=6.2,
            markeredgewidth=0,
            label=name,
            zorder=3
        )


# ============================================================
# 绘制两条断轴斜杠
# ============================================================

def draw_double_break_marks(ax_bottom):
    """
    在纵坐标断轴处绘制两条分开的平行斜杠。

    slash_dx:
        控制斜杠水平方向长度。

    slash_dy:
        控制斜杠竖直方向长度。

    slash_gap:
        控制两条斜杠中心之间的距离。
        数值越大，两条斜杠间距越大。
    """

    slash_dx = 0.014
    slash_dy = 0.018
    slash_gap = 0.034

    break_style = dict(
        color='#555555',
        clip_on=False,
        linewidth=1.15,
        solid_capstyle='round',
        zorder=20
    )

    # 两条斜杠的中心位置：
    # 一条位于接缝下方，一条位于接缝上方
    centers = [
        1.0 - slash_gap,
        1.0 + slash_gap
    ]

    for center_y in centers:
        ax_bottom.plot(
            (-slash_dx, slash_dx),
            (
                center_y - slash_dy,
                center_y + slash_dy
            ),
            transform=ax_bottom.transAxes,
            **break_style
        )


# ============================================================
# 图例
# ============================================================

legend_handles = [
    Line2D(
        [0], [0],
        color=PURPLE,
        marker='o',
        linewidth=2.2,
        markersize=6.2,
        label='OA'
    ),

    Line2D(
        [0], [0],
        color=GREEN,
        marker='^',
        linewidth=2.2,
        markersize=6.2,
        label='AA'
    ),

    Line2D(
        [0], [0],
        color=ORANGE,
        marker='s',
        linestyle='--',
        linewidth=2.2,
        markersize=6.2,
        label='KAPPA'
    ),
]

parameter_handle = Line2D(
    [0], [0],
    color=BLUE,
    marker='D',
    linestyle=':',
    linewidth=2.2,
    markersize=5.8,
    label='Params'
)


# ============================================================
# 创建画布
# ============================================================

RESULT_DIR = Path(__file__).resolve().parent / 'Result_Sensitivity'
TITLE_FONT_SIZE = 13

# Preserve the physical aspect ratio of one cell while adapting to the number
# of active panels (three active panels use one row; six use two rows).
GRID_COLUMNS = 3
GRID_ROWS = max(1, (len(panels) + GRID_COLUMNS - 1) // GRID_COLUMNS)
OVERVIEW_FIGSIZE = (14.05, 3.29 * GRID_ROWS)
GRID_LEFT, GRID_RIGHT = 0.035, 0.978
GRID_BOTTOM, GRID_TOP = 0.065, 0.94
GRID_WSPACE, GRID_HSPACE = 0.25, 0.37


def _overview_panel_figsize():
    """Return the physical size of a single overview-grid cell in inches."""
    grid_width = OVERVIEW_FIGSIZE[0] * (GRID_RIGHT - GRID_LEFT)
    grid_height = OVERVIEW_FIGSIZE[1] * (GRID_TOP - GRID_BOTTOM)
    panel_width = grid_width / (GRID_COLUMNS + GRID_WSPACE * (GRID_COLUMNS - 1))
    panel_height = grid_height / (GRID_ROWS + GRID_HSPACE * (GRID_ROWS - 1))
    return panel_width, panel_height


# Every standalone panel uses exactly the same canvas and axes rectangle.  The
# figure size is derived from one overview-grid cell, so the physical width and
# height of the plotting area also match the overview panels exactly.
INDIVIDUAL_LEFT, INDIVIDUAL_RIGHT = 0.14, 0.84
INDIVIDUAL_BOTTOM, INDIVIDUAL_TOP = 0.16, 0.88


def _individual_figsize():
    panel_width, panel_height = _overview_panel_figsize()
    return (
        panel_width / (INDIVIDUAL_RIGHT - INDIVIDUAL_LEFT),
        panel_height / (INDIVIDUAL_TOP - INDIVIDUAL_BOTTOM),
    )


INDIVIDUAL_FIGSIZE = _individual_figsize()

PANEL_FILENAMES = [
    'rho0_sensitivity.png',
    'dimension_sensitivity.png',
    'sinkhorn_sensitivity.png',
]


def _draw_panel_axis(ax, panel, x):
    """Draw the common lines, error bands, and optimal-parameter marker."""
    draw_series(ax, panel, x)
    style_axis(ax)
    ax.axvline(
        panel['best'],
        color='#666666',
        linestyle='--',
        linewidth=1.6,
        alpha=0.75,
        zorder=2
    )
    ax.set_xlim(-0.5, len(x) - 0.5)


def _draw_parameter_count_axis(ax, panel, x, compact=False):
    """Draw an optional trainable-parameter curve on a secondary y-axis."""
    if 'parameter_counts' not in panel:
        return None

    parameter_ax = ax.twinx()
    parameter_values_m = panel['parameter_counts'] / 1_000_000.0
    parameter_ax.plot(
        x,
        parameter_values_m,
        color=BLUE,
        marker='D',
        linestyle=':',
        linewidth=2.2,
        markersize=5.8,
        markeredgewidth=0,
        label='Params',
        zorder=4,
    )
    parameter_ax.set_ylim(*panel['parameter_ylims'])
    parameter_ax.set_yticks(panel['parameter_yticks'])
    parameter_ax.set_ylabel(
        'Params (M)' if compact else 'Parameters (M)',
        color=BLUE,
        fontsize=9 if compact else 11,
        labelpad=1 if compact else 5,
    )
    parameter_ax.tick_params(
        axis='y',
        direction='out',
        length=3.5,
        width=0.9,
        colors=BLUE,
        pad=2,
        labelsize=9 if compact else None,
    )
    parameter_ax.spines['right'].set_color(BLUE)
    parameter_ax.spines['right'].set_linewidth(1.0)
    parameter_ax.grid(False)
    return parameter_ax


def _add_panel_legend(ax, panel):
    handles = list(legend_handles)
    if 'parameter_counts' in panel:
        handles.append(parameter_handle)

    ax.legend(
        handles=handles,
        loc='lower center',
        ncol=len(handles),
        frameon=True,
        framealpha=0.85,
        fancybox=True,
        borderpad=0.25,
        handlelength=1.8,
        columnspacing=1.0,
        bbox_to_anchor=(0.5, 0.01)
    )


def save_individual_panel(panel, output_path):
    """Save one parameter-sensitivity panel with the same style as the overview."""
    x = np.arange(len(panel['labels']))

    if panel.get('broken', False):
        figure = plt.figure(figsize=INDIVIDUAL_FIGSIZE, dpi=100)
        grid = GridSpec(
            2,
            1,
            figure=figure,
            left=INDIVIDUAL_LEFT,
            right=INDIVIDUAL_RIGHT,
            bottom=INDIVIDUAL_BOTTOM,
            top=INDIVIDUAL_TOP,
            height_ratios=[1.62, 1.0],
            hspace=0.0,
        )
        ax_top = figure.add_subplot(grid[0])
        ax_bottom = figure.add_subplot(grid[1], sharex=ax_top)

        for ax in (ax_top, ax_bottom):
            _draw_panel_axis(ax, panel, x)

        ax_top.set_ylim(*panel['top_ylim'])
        ax_bottom.set_ylim(*panel['bottom_ylim'])
        ax_top.set_yticks(panel['top_ticks'])
        ax_bottom.set_yticks(panel['bottom_ticks'])
        ax_top.spines['bottom'].set_visible(False)
        ax_bottom.spines['top'].set_visible(False)
        ax_top.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
        ax_bottom.set_xticks(x)
        ax_bottom.set_xticklabels(panel['labels'])
        draw_double_break_marks(ax_bottom)
        ax_top.set_title(panel['title'], pad=7, fontsize=TITLE_FONT_SIZE)
        _add_panel_legend(ax_bottom, panel)
    else:
        figure, ax = plt.subplots(figsize=INDIVIDUAL_FIGSIZE, dpi=100)
        figure.subplots_adjust(
            left=INDIVIDUAL_LEFT,
            right=INDIVIDUAL_RIGHT,
            bottom=INDIVIDUAL_BOTTOM,
            top=INDIVIDUAL_TOP,
        )
        _draw_panel_axis(ax, panel, x)
        ax.set_ylim(*panel['ylims'])
        ax.set_yticks(panel['yticks'])
        ax.set_xticks(x)
        ax.set_xticklabels(panel['labels'])
        ax.set_title(panel['title'], pad=7, fontsize=TITLE_FONT_SIZE)
        _draw_parameter_count_axis(ax, panel, x)
        _add_panel_legend(ax, panel)

    # Do not use bbox_inches='tight': it would crop each PNG differently.
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


fig = plt.figure(
    figsize=OVERVIEW_FIGSIZE,
    dpi=100
)

outer = GridSpec(
    GRID_ROWS,
    GRID_COLUMNS,
    figure=fig,
    left=GRID_LEFT,
    right=GRID_RIGHT,
    bottom=GRID_BOTTOM,
    top=GRID_TOP,
    wspace=GRID_WSPACE,
    hspace=GRID_HSPACE
)


# ============================================================
# 绘制六个子图
# ============================================================

for i, panel in enumerate(panels):

    row, col = divmod(i, GRID_COLUMNS)
    x = np.arange(len(panel['labels']))

    # --------------------------------------------------------
    # 带纵坐标断轴的子图
    # --------------------------------------------------------
    if panel.get('broken', False):

        inner = GridSpecFromSubplotSpec(
            2,
            1,
            subplot_spec=outer[row, col],
            height_ratios=[1.62, 1.0],
            hspace=0.0
        )

        ax_top = fig.add_subplot(inner[0])
        ax_bottom = fig.add_subplot(
            inner[1],
            sharex=ax_top
        )

        # 分别在上下坐标轴绘制相同曲线
        for ax in [ax_top, ax_bottom]:

            draw_series(
                ax,
                panel,
                x
            )

            style_axis(ax)

            # 最佳参数位置竖直虚线
            ax.axvline(
                panel['best'],
                color='#666666',
                linestyle='--',
                linewidth=1.6,
                alpha=0.75,
                zorder=2
            )

            ax.set_xlim(
                -0.5,
                len(x) - 0.5
            )

        # 设置上下两部分纵坐标范围
        ax_top.set_ylim(
            *panel['top_ylim']
        )

        ax_bottom.set_ylim(
            *panel['bottom_ylim']
        )

        ax_top.set_yticks(
            panel['top_ticks']
        )

        ax_bottom.set_yticks(
            panel['bottom_ticks']
        )

        # 隐藏断轴接缝处的边框
        ax_top.spines['bottom'].set_visible(False)
        ax_bottom.spines['top'].set_visible(False)

        # 上方坐标轴不显示横坐标刻度
        ax_top.tick_params(
            axis='x',
            which='both',
            bottom=False,
            labelbottom=False
        )

        # 下方坐标轴显示横坐标标签
        ax_bottom.set_xticks(x)
        ax_bottom.set_xticklabels(
            panel['labels']
        )

        # 绘制两条分开的平行小斜杠
        draw_double_break_marks(
            ax_bottom
        )

        # 子图标题
        ax_top.set_title(
            panel['title'],
            pad=7,
            fontsize=TITLE_FONT_SIZE
        )

        # 图例
        ax_bottom.legend(
            handles=legend_handles,
            loc='lower center',
            ncol=3,
            frameon=True,
            framealpha=0.85,
            fancybox=True,
            borderpad=0.25,
            handlelength=2.0,
            columnspacing=1.3,
            bbox_to_anchor=(0.5, 0.01)
        )

    # --------------------------------------------------------
    # 普通连续纵坐标子图
    # --------------------------------------------------------
    else:

        ax = fig.add_subplot(
            outer[row, col]
        )

        draw_series(
            ax,
            panel,
            x
        )

        style_axis(ax)

        # 最佳参数位置竖直虚线
        ax.axvline(
            panel['best'],
            color='#666666',
            linestyle='--',
            linewidth=1.6,
            alpha=0.75,
            zorder=2
        )

        ax.set_xlim(
            -0.5,
            len(x) - 0.5
        )

        ax.set_ylim(
            *panel['ylims']
        )

        ax.set_yticks(
            panel['yticks']
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            panel['labels']
        )

        ax.set_title(
            panel['title'],
            pad=7,
            fontsize=TITLE_FONT_SIZE
        )

        _draw_parameter_count_axis(
            ax,
            panel,
            x,
            compact=True
        )

        ax.legend(
            handles=(
                legend_handles + [parameter_handle]
                if 'parameter_counts' in panel
                else legend_handles
            ),
            loc='lower center',
            ncol=4 if 'parameter_counts' in panel else 3,
            frameon=True,
            framealpha=0.85,
            fancybox=True,
            borderpad=0.25,
            handlelength=1.8,
            columnspacing=1.0,
            bbox_to_anchor=(0.5, 0.01)
        )


# ============================================================
# 保存并显示图片
# ============================================================

RESULT_DIR.mkdir(parents=True, exist_ok=True)
overview_path = RESULT_DIR / 'reproduced_sensitivity.png'

fig.savefig(
    overview_path,
    dpi=100,
    bbox_inches=None
)

print(f'[Saved] Overview: {overview_path}')
for panel, filename in zip(panels, PANEL_FILENAMES):
    panel_path = RESULT_DIR / filename
    save_individual_panel(panel, panel_path)
    print(f'[Saved] Panel: {panel_path}')

plt.show()
