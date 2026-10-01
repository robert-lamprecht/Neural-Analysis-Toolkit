import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import scipy.io
from pathlib import Path


class ChannelMapLoader:
    """Load and query a SpikeGLX / Kilosort channel map from a .mat file.

    The .mat file is expected to contain the standard Kilosort fields:
    chanMap, chanMap0ind, connected, xcoords, ycoords, kcoords, name.

    Parameters
    ----------
    file_path : str or Path
        Path to the .mat channel map file.
    """

    def __init__(self, file_path):
        self.file_path = Path(file_path)
        self._load()

    @classmethod
    def from_phy(cls, data_dir, name=None):
        """Build a channel map from a Kilosort / phy output folder.

        Reads ``channel_positions.npy``, ``channel_map.npy`` and a per-channel
        shank array (``channel_shanks.npy`` or phy's ``channel_groups.npy``)
        instead of a ``.mat`` file. Use this for recordings sorted without a
        4-shank ``.mat`` map — e.g. single-shank recordings, where every
        channel is on shank 0.

        Parameters
        ----------
        data_dir : str or Path
            Folder containing the sort output (e.g. the ``phy`` directory).
        name : str, optional
            Display name. Defaults to the parent folder name.

        Returns
        -------
        ChannelMapLoader
        """
        data_dir = Path(data_dir)
        positions = np.load(data_dir / 'channel_positions.npy')
        chan_ids  = np.load(data_dir / 'channel_map.npy').flatten().astype(int)

        shanks = None
        for fname in ('channel_shanks.npy', 'channel_groups.npy'):
            if (data_dir / fname).exists():
                shanks = np.load(data_dir / fname).flatten()
                break
        if shanks is None:
            shanks = np.zeros(len(chan_ids))

        obj = cls.__new__(cls)
        obj.file_path = data_dir
        obj.df = pd.DataFrame({
            'channel_id': chan_ids,
            'connected':  True,                 # sorted channels are the used set
            'x_coord':    positions[:, 0],
            'y_coord':    positions[:, 1],
            'shank':      shanks,
        })
        obj.name = name or data_dir.parent.name

        print(f"Loaded channel map : {obj.name} (from phy output)")
        print(f"Total channels     : {len(obj.df)}")
        print(f"Shanks             : {sorted(obj.df['shank'].unique().astype(int).tolist())}")
        return obj

    def _load(self):
        if not self.file_path.exists():
            raise FileNotFoundError(f"Channel map file not found: {self.file_path}")

        mat = scipy.io.loadmat(self.file_path)

        self.df = pd.DataFrame({
            'channel_id': mat['chanMap0ind'].flatten().astype(int),
            'connected':  mat['connected'].flatten().astype(bool),
            'x_coord':    mat['xcoords'].flatten(),
            'y_coord':    mat['ycoords'].flatten(),
            'shank':      mat['kcoords'].flatten(),
        })

        self.name = str(mat['name'].flatten()[0])
        print(f"Loaded channel map : {self.name}")
        print(f"Total channels     : {len(self.df)}")
        print(f"Connected channels : {self.df['connected'].sum()}")
        print(f"Shanks             : {sorted(self.df['shank'].unique().astype(int).tolist())}")

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_connected(self) -> pd.DataFrame:
        """Return only connected channels."""
        return self.df[self.df['connected']].copy()

    def get_shank(self, shank_number) -> pd.DataFrame:
        """Return all channels on a given shank."""
        return self.df[self.df['shank'] == shank_number].copy()

    def summary(self):
        """Print a per-shank channel count summary."""
        print(f"\nChannel map: {self.name}")
        for shank in sorted(self.df['shank'].unique()):
            s = self.get_shank(shank)
            print(f"  Shank {int(shank)}: {len(s)} total, {s['connected'].sum()} connected")

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_layout(self, connected_only: bool = True, show_channel_ids: bool = True,
                    fontsize: int = 7, figsize: tuple = (12, 8)):
        """Plot physical channel positions coloured by shank.

        Parameters
        ----------
        connected_only : bool
            If True, only connected channels are shown. Default True.
        show_channel_ids : bool
            Annotate each channel with its ID. Default True.
        fontsize : int
            Font size for channel ID annotations. Default 7.
        figsize : tuple
            Figure size. Default (12, 8).
        """
        plot_df = self.get_connected() if connected_only else self.df
        suffix = " (connected only)" if connected_only else ""

        fig, ax = plt.subplots(figsize=figsize)

        for shank in sorted(plot_df['shank'].unique()):
            sd = plot_df[plot_df['shank'] == shank]
            ax.scatter(sd['x_coord'], sd['y_coord'],
                       label=f"Shank {int(shank)}", s=50, alpha=0.8)

            if show_channel_ids:
                for _, row in sd.iterrows():
                    ax.annotate(str(int(row['channel_id'])),
                                (row['x_coord'], row['y_coord']),
                                ha='center', va='center',
                                fontsize=fontsize, fontweight='bold')

        ax.set_xlabel("X (µm)")
        ax.set_ylabel("Y / Depth (µm)")
        ax.set_title(f"Channel layout{suffix}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        fig.tight_layout()
        plt.show()
        return fig, ax


def plot_units_on_probe(
    units_df: pd.DataFrame,
    channel_map: ChannelMapLoader = None,
    connected_only: bool = True,
    figsize: tuple = None,
):
    """Plot sorted units at their recording depths, one subplot per shank.

    Each panel uses a schematic local coordinate system:
      - x = 0 and x = 1  →  the two electrode columns (grey dots)
      - x = 2            →  units (coloured dots, clearly separated)

    This avoids the confusing three-column appearance caused by mixing
    absolute x-coordinates when electrode columns are only ~32 µm apart.

    Parameters
    ----------
    units_df : pd.DataFrame
        DataFrame returned by load_units_by_shank_and_depth. Must contain
        'depth', 'sh'. Optional: 'group' (e.g. 'good', 'mua').
    channel_map : ChannelMapLoader, optional
        If provided, electrode positions are drawn as grey reference dots.
    connected_only : bool
        Only show connected channels. Default True.
    figsize : tuple, optional
        Figure size. Defaults to (3 * n_shanks, 8).

    Returns
    -------
    fig, axes : matplotlib Figure and array of Axes
    """
    if units_df.empty:
        print("units_df is empty. Cannot generate plot.")
        return

    shanks = sorted(units_df['sh'].unique())
    n_shanks = len(shanks)
    figsize = figsize or (3 * n_shanks, 8)

    group_colors = {'good': '#2196F3', 'mua': '#FF9800'}
    default_color = '#9E9E9E'

    # Fixed schematic x positions — independent of real probe coordinates
    X_COL_A  = 0   # left electrode column
    X_COL_B  = 1   # right electrode column (NP 2.0 has 2 cols per shank)
    X_UNITS  = 2   # units plotted clearly to the right of the electrodes

    fig, axes = plt.subplots(1, n_shanks, figsize=figsize, sharey=False)
    if n_shanks == 1:
        axes = [axes]

    for ax, shank in zip(axes, shanks):

        # --- Electrode columns (schematic) ---
        if channel_map is not None:
            chan_df = channel_map.get_connected() if connected_only else channel_map.df
            shank_chans = chan_df[chan_df['shank'] == shank]

            if not shank_chans.empty:
                # Map the two real x-coord values onto X_COL_A and X_COL_B
                x_vals = sorted(shank_chans['x_coord'].unique())
                x_map = {x_vals[i]: (X_COL_A if i == 0 else X_COL_B)
                         for i in range(len(x_vals))}
                local_x = shank_chans['x_coord'].map(x_map)
                ax.scatter(local_x, shank_chans['y_coord'],
                           c='#D0D0D0', s=25, zorder=1, label='Channels',
                           edgecolors='none')

        # --- Units ---
        shank_units = units_df[units_df['sh'] == shank]

        if 'group' in shank_units.columns:
            for group, grp_df in shank_units.groupby('group'):
                color = group_colors.get(group, default_color)
                ax.scatter(np.full(len(grp_df), X_UNITS), grp_df['depth'],
                           c=color, s=60, zorder=2, label=group, alpha=0.9,
                           edgecolors='white', linewidths=0.4)
        else:
            ax.scatter(np.full(len(shank_units), X_UNITS), shank_units['depth'],
                       c=default_color, s=60, zorder=2, alpha=0.9,
                       edgecolors='white', linewidths=0.4)

        # --- Formatting ---
        ax.set_title(f"Shank {int(shank)}", fontsize=13, fontweight='bold')
        ax.set_ylabel("Depth (µm)" if ax is axes[0] else "")
        ax.set_xticks([X_COL_A, X_COL_B, X_UNITS])
        ax.set_xticklabels(['Col A', 'Col B', 'Units'], fontsize=8)
        ax.set_xlim(-0.5, 2.8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(fontsize=9, frameon=False)

    fig.tight_layout()
    plt.show()
    return fig, axes


def plot_unit_locations(
    units_df: pd.DataFrame,
    channel_map: ChannelMapLoader,
    connected_only: bool = True,
    dot_scale: float = 40.0,
    color_by_group: bool = True,
    figsize: tuple = (6, 8),
    title: str = None,
):
    """Plot unit locations on a schematic of all shanks in a single figure.

    Each shank is drawn as a rectangle based on the channel map geometry.
    Units are shown as dots at the shank's centre x and their recorded depth.
    Dot size scales with the number of units at the same depth on that shank.

    Parameters
    ----------
    units_df : pd.DataFrame
        Must contain 'depth' and 'sh'. Optional: 'group' ('good', 'mua').
    channel_map : ChannelMapLoader
        Used to determine shank geometry (x range, y range).
    connected_only : bool
        Use only connected channels to compute shank bounds. Default True.
    dot_scale : float
        Base size for unit dots. Dot area = dot_scale * n_units_at_depth.
    color_by_group : bool
        Colour units by 'good'/'mua' if the column exists. Default True.
    figsize : tuple
        Figure size. Default (6, 8).
    title : str, optional
        Figure title.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if units_df.empty:
        print("units_df is empty. Cannot generate plot.")
        return

    chan_df = channel_map.get_connected() if connected_only else channel_map.df
    shanks = sorted(chan_df['shank'].unique())

    group_colors  = {'good': '#2196F3', 'mua': '#FF9800'}
    default_color = '#E53935'   # red, matching the reference style
    shank_padding = 10          # µm padding around electrode extents for the rectangle

    fig, ax = plt.subplots(figsize=figsize)

    for shank in shanks:
        shank_chans = chan_df[chan_df['shank'] == shank]

        x_min = shank_chans['x_coord'].min() - shank_padding
        x_max = shank_chans['x_coord'].max() + shank_padding
        y_min = shank_chans['y_coord'].min() - shank_padding
        y_max = shank_chans['y_coord'].max() + shank_padding
        x_centre = (x_min + x_max) / 2

        # Draw shank outline
        rect = mpatches.FancyBboxPatch(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            boxstyle="round,pad=2", linewidth=1,
            edgecolor='#BDBDBD', facecolor='#F5F5F5', zorder=1,
        )
        ax.add_patch(rect)

        # Units on this shank
        shank_units = units_df[units_df['sh'] == shank]
        if shank_units.empty:
            continue

        # Scale dot by number of units at each depth
        depth_counts = shank_units.groupby('depth').size().rename('count').reset_index()
        shank_units = shank_units.merge(depth_counts, on='depth', how='left')

        if color_by_group and 'group' in shank_units.columns:
            for group, grp_df in shank_units.groupby('group'):
                color = group_colors.get(group, default_color)
                ax.scatter(
                    np.full(len(grp_df), x_centre),
                    grp_df['depth'],
                    s=grp_df['count'] * dot_scale,
                    c=color, zorder=3, alpha=0.85,
                    edgecolors='white', linewidths=0.4,
                    label=group if shank == shanks[0] else '_nolegend_',
                )
        else:
            ax.scatter(
                np.full(len(shank_units), x_centre),
                shank_units['depth'],
                s=shank_units['count'] * dot_scale,
                c=default_color, zorder=3, alpha=0.85,
                edgecolors='white', linewidths=0.4,
                label='units' if shank == shanks[0] else '_nolegend_',
            )

        # Shank label above rectangle
        ax.text(x_centre, y_max + 15, f"Shank {int(shank)}",
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel("Depth (µm)", fontsize=11)
    ax.set_xlabel("")
    ax.set_xticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=9, frameon=False, title="Unit type")

    if title:
        ax.set_title(title, fontsize=12)

    ax.autoscale()
    ax.set_aspect('equal')
    fig.tight_layout()
    plt.show()
    return fig, ax
