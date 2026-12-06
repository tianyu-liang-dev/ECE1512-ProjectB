"""Shared matplotlib style for all report figures (IEEE column = 3.5 in, page = 7.16 in)."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

COL, PAGE = 3.5, 7.16
COLORS = dict(jpeg='#f47230', cnn='#00b894', dnn='#257de0', dnn2='#6a4ce2', grey='#666666',
              jpeg_light='#f7a072', red='#ec4647', green='#008a17', yellow='#f2a600')


def setup():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.8, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'lines.linewidth': 1.4,
        'lines.markersize': 4, 'axes.grid': True, 'grid.color': '#dddddd', 'grid.linewidth': 0.4,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
        'savefig.dpi': 300, 'figure.dpi': 150, 'axes.axisbelow': True,
    })


def save(fig, path):
    fig.savefig(path, bbox_inches='tight', pad_inches=0.02, metadata={'Software': None})
    plt.close(fig)
