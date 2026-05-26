#!/usr/bin/env python
"""
generate_summary_pdf.py
=======================
Generates a single multi-page PDF summarising a SpineNp recording session.

USAGE
-----
1. Fill in the CONFIG block below.
2. Run:  python generate_summary_pdf.py
3. Open OUTPUT_PDF.
"""

# ===========================================================================
# CONFIG — edit everything in this block before running
# ===========================================================================

# ── Data paths ───────────────────────────────────────────────────────────────
DATA_DIR       = r"D:\Rob\Mianserin\Payload\catgt_Payload_g0\Payload_g0_imec0\imec0_ks4"
PARENT_DIR     = r"D:\Rob\Mianserin\Payload"
RECORDING_NAME = "Payload"
CHANNEL_MAP    = r"C:\Users\RobLamp\SpineNpAnalysis\ProbeMaps\patchy_20250703_loc1_g0_tcat.imec0.ap_chanMap.mat"
OUTPUT_PDF     = r"D:\Rob\Mianserin\Payload\Payload_summary_report.pdf"

# ── Analysis settings ────────────────────────────────────────────────────────
UNIT_TYPE = 'good_and_mua'          # 'good', 'mua', 'good_and_mua', or 'all'
COMBINE   = {'post_drug': [2, 3]}   # merge gates 2 + 3 into a single 'post_drug'
CONDS     = ['baseline', 'post_injury', 'post_drug']
MIN_FR    = 0.1                     # Hz — min firing rate for heatmap and PCA

# ── Experiment metadata ───────────────────────────────────────────────────────
SUBJECT_ID = "Payload"

EXPERIMENT_SUMMARY = """\
First Mianserin experiment including the neuropixel recording. 
Neuropixel probe was inserted into L4/L5 spinal cord segment. 15 minutes of baseline activity were recorded followed by
complete transection caused by inserting scalpal between T-12 and T-13 vertebrae. 15 minutes of post injury activity were recorded. 
Mianserin was applied directly to the cord and 15 minutes of post drug activity were attempted; however, mouse died after 10 minutes.
It is possible we need to reduce the dosing of the drug when applying directly rather intrathecally as it could have respiratory depressing
effects. 
"""

MAIN_TAKEAWAYS = """\
- Key finding 1: There is a shift in firing rate after injury. Some units show a strong increase in firing rate,
while others show a decrease or no change. Highlights: Figs 2,3,4\
- Key finding 2: Mianserin appears to partially reverse the injury-induced changes in firing rate for a subset of units, 
but the effect is not uniform across the population. Highlights: Figs 6,7,8,9\
- Key finding 3: PCA analysis reveals distinct population states before and after injury. 
Mianserin administration induces a novel population state distinct from both baseline and post-injury states. Highlights: Figs 10\
"""

# ── Per-figure captions (one sentence each) ───────────────────────────────────
# Each caption appears at the bottom of its figure page.
# Leave a string empty ("") to omit the caption for that figure.
FIGURE_CAPTIONS = {
    'unit_locations':   "Units are distributed across all four shanks spanning the full "
                        "dorsoventral extent of the spinal cord.",
    'spike_raster':     "Stable spiking activity is observed throughout the recording with "
                        "clear changes at the time of injury and drug application.",
    'zoomed_raster':    "First 60 s of each condition showing the transition in population "
                        "spiking activity.",
    'heatmap':          "Z-scored firing rates reveal diverse unit-level responses to injury "
                        "and drug administration across all shanks.",
    'fr_landscape':     "Firing rate distributions confirm a suitable baseline rate cutoff "
                        "for fold-change classification.",
    'classification':   "The majority of classifiable units show a significant change in "
                        "firing rate following injury.",
    'response_summary': "A subset of injury-responsive units show recovery toward baseline "
                        "firing rates following drug administration.",
    'probe_injury':     "Injury-responsive units are distributed across laminar zones on "
                        "all four shanks.",
    'probe_drug':       "Drug-responsive units show a laminar preference consistent with "
                        "intermediate/interneuron layers in the cord. We will confirm this with histology.",
    'pca':              "The population state is substantially displaced from baseline "
                        "following injury and enters a new, distinct state after drug administration.",
}

# 'probe_combined' caption is used for the combined Figures 8-9 page.
# If omitted, falls back to 'probe_injury'.  Add it here if desired:
# FIGURE_CAPTIONS['probe_combined'] = "..."

# ===========================================================================
# END CONFIG — do not edit below unless you know what you are doing
# ===========================================================================

import io
import re
import sys
import textwrap
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spine_np.data_loading import load_spikes_with_amps, create_df_from_loaded_data
from spine_np.conditions   import (parse_gate_boundaries, build_condition_map,
                                   filter_spikes_by_condition)
from spine_np.analysis     import (compute_firing_rates, classify_unit_responses,
                                   compute_population_pca)
from spine_np.probe        import ChannelMapLoader, plot_unit_locations
from spine_np.plotting     import (
    plot_drift_scatter,
    plot_fr_landscape,
    plot_injury_summary,
    plot_drug_effect_summary,
    plot_response_on_probe,
    plot_population_trajectory,
)

# ---------------------------------------------------------------------------
# Page geometry (US Letter portrait)
# ---------------------------------------------------------------------------
PAGE_W, PAGE_H = 8.5, 11.0
HEADER_FRAC    = 0.082   # header band at top of every figure page
CAPTION_FRAC   = 0.095   # caption band directly below header
SIDE_MARGIN    = 0.25    # inches — left/right margin for content
VERT_MARGIN    = 0.20    # inches — bottom margin for content

COND_COLORS = {
    'baseline':    '#78909C',
    'post_injury': '#EF5350',
    'post_drug':   '#42A5F5',
}

# Three distinct colours used to link highlighted probe units to their waveforms.
_HIGHLIGHT_COLORS = ['#E53935', '#1E88E5', '#43A047']
_WAVEFORM_SEED    = 0   # change to get a different random draw of example units

# Figure registry — (label, title, caption-key)
# Figures 8 and 9 are combined on one page.
_FIGURES = [
    ('Figure 1',    'Distribution of Units Along Shanks',     'unit_locations'),
    ('Figure 2',    'Spike Raster Across Recording',           'spike_raster'),
    ('Figure 3',    'Zoomed Spike Rasters',                    'zoomed_raster'),
    ('Figure 4',    'Average Firing Rate Across Conditions',   'heatmap'),
    ('Figure 5',    'Firing Rate Landscapes',                  'fr_landscape'),
    ('Figure 6',    'Unit Response Classification Summary',    'classification'),
    ('Figure 7',    'Injury & Drug Response Summary',          'response_summary'),
    ('Figures 8-9', 'Unit Responses on Probe',                 'probe_combined'),
    ('Figure 10',   'Population State Trajectory (PCA)',       'pca'),
]
_FIG_START_PAGE = 3   # title=1, contents=2, first figure=3


# ===========================================================================
# Core helpers
# ===========================================================================

def _save(pdf: PdfPages, fig: plt.Figure) -> None:
    """Write *fig* to *pdf* and free memory."""
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def _fig_to_img(fig: plt.Figure, dpi: int = 180):
    """Render *fig* to a numpy RGBA array and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    buf.seek(0)
    img = plt.imread(buf)
    plt.close(fig)
    return img


def _make_figure_page(content_fig: plt.Figure,
                      label: str, title: str,
                      caption: str, page_num: int) -> plt.Figure:
    """Embed *content_fig* in a US Letter page with header + caption.

    The content figure is rendered to PNG and re-embedded, preserving its
    original aspect ratio regardless of how tall or wide it is.
    Caption appears directly below the header band.
    """
    img = _fig_to_img(content_fig, dpi=180)
    img_h_px, img_w_px = img.shape[:2]
    img_w_in = img_w_px / 180.0
    img_h_in = img_h_px / 180.0

    # Content zone: below header + caption, above bottom margin
    header_h_in  = PAGE_H * HEADER_FRAC
    caption_h_in = PAGE_H * CAPTION_FRAC
    avail_w_in   = PAGE_W - 2 * SIDE_MARGIN
    avail_h_in   = PAGE_H - header_h_in - caption_h_in - VERT_MARGIN

    # Scale to fit, never upscale
    scale     = min(avail_w_in / img_w_in, avail_h_in / img_h_in, 1.0)
    disp_w_in = img_w_in * scale
    disp_h_in = img_h_in * scale

    # Centre horizontally; align to top of content zone
    content_top_in = PAGE_H - header_h_in - caption_h_in
    x0_in = (PAGE_W - disp_w_in) / 2
    # Vertically centre within the available content zone
    y0_in = VERT_MARGIN + (avail_h_in - disp_h_in) / 2
    y0_in = max(y0_in, VERT_MARGIN)

    # Convert to figure fractions
    x0    = x0_in    / PAGE_W
    y0    = y0_in    / PAGE_H
    w_fr  = disp_w_in / PAGE_W
    h_fr  = disp_h_in / PAGE_H

    page = plt.figure(figsize=(PAGE_W, PAGE_H))
    page.patch.set_facecolor('white')

    # ── Embedded content ─────────────────────────────────────────────────
    ax_img = page.add_axes([x0, y0, w_fr, h_fr])
    ax_img.imshow(img, aspect='auto', interpolation='antialiased')
    ax_img.set_axis_off()

    # ── Header band ───────────────────────────────────────────────────────
    hdr_bot = 1.0 - HEADER_FRAC
    page.add_artist(FancyBboxPatch(
        (0, hdr_bot), 1, HEADER_FRAC,
        transform=page.transFigure, zorder=10,
        boxstyle='square,pad=0', facecolor='#ECEFF1', edgecolor='none',
        clip_on=False,
    ))
    mid_y = hdr_bot + HEADER_FRAC / 2
    page.text(0.03, mid_y, label, va='center', ha='left',
              fontsize=8, fontweight='bold', color='#90A4AE',
              transform=page.transFigure, zorder=11)
    page.text(0.14, mid_y, title, va='center', ha='left',
              fontsize=11, fontweight='bold', color='#263238',
              transform=page.transFigure, zorder=11)
    page.text(0.97, mid_y, str(page_num), va='center', ha='right',
              fontsize=9, color='#78909C',
              transform=page.transFigure, zorder=11)
    page.add_artist(Line2D([0, 1], [hdr_bot, hdr_bot],
                           transform=page.transFigure,
                           color='#CFD8DC', lw=1, zorder=11))

    # ── Caption below header ──────────────────────────────────────────────
    cap_bot = hdr_bot - CAPTION_FRAC
    if caption:
        wrapped = '\n'.join(textwrap.wrap(caption, width=105))
        cap_mid = hdr_bot - CAPTION_FRAC / 2
        page.text(0.04, cap_mid, f'▶  {wrapped}',
                  va='center', ha='left', fontsize=8.5,
                  color='#546E7A', style='italic',
                  transform=page.transFigure, zorder=11)
    page.add_artist(Line2D([0, 1], [cap_bot, cap_bot],
                           transform=page.transFigure,
                           color='#ECEFF1', lw=0.8, zorder=11))

    return page


# ===========================================================================
# Title page
# ===========================================================================

def _parse_takeaways(text: str):
    """Return list of (bold_label, description) from MAIN_TAKEAWAYS text."""
    items = re.findall(
        r'-\s*(Key\s+finding\s*\d+)\s*:\s*(.*?)(?=\s*-\s*Key\s+finding\s*\d+|\Z)',
        text, re.DOTALL | re.IGNORECASE,
    )
    if items:
        return [(lbl.strip(), ' '.join(desc.strip().split())) for lbl, desc in items]
    # Fallback: treat each non-empty line as a plain bullet
    return [('', ln.strip()) for ln in text.splitlines() if ln.strip()]


def _title_page(subject_id: str, summary_text: str,
                takeaways_text: str) -> plt.Figure:
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    fig.patch.set_facecolor('white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    # ── Dark header bar ───────────────────────────────────────────────────
    ax.add_patch(FancyBboxPatch((0, 0.88), 1, 0.12,
                                transform=ax.transAxes,
                                boxstyle='square,pad=0',
                                facecolor='#263238', edgecolor='none'))
    ax.text(0.5, 0.945, 'Experiment Summary',
            ha='center', va='center', fontsize=26, fontweight='bold',
            color='white', transform=ax.transAxes)

    # ── Subject / date ────────────────────────────────────────────────────
    ax.text(0.5, 0.84, f'Subject ID:  {subject_id}',
            ha='center', va='center', fontsize=13, color='#37474F',
            transform=ax.transAxes)
    ax.text(0.5, 0.805, f'Analysis Date:  {date.today().strftime("%B %d, %Y")}',
            ha='center', va='center', fontsize=11, color='#78909C',
            transform=ax.transAxes)

    ax.add_artist(Line2D([0.06, 0.94], [0.775, 0.775],
                         transform=ax.transAxes, color='#CFD8DC', lw=1))

    # ── Experimental Summary ──────────────────────────────────────────────
    y = 0.755
    ax.text(0.06, y, 'Experimental Summary',
            ha='left', va='top', fontsize=10, fontweight='bold',
            color='#263238', transform=ax.transAxes)
    y -= 0.030

    # Respect natural line breaks in the summary, then wrap each paragraph
    for para in summary_text.strip().splitlines():
        para = para.strip()
        if not para:
            y -= 0.010
            continue
        for line in textwrap.wrap(para, width=90):
            ax.text(0.06, y, line, ha='left', va='top', fontsize=9,
                    color='#37474F', transform=ax.transAxes, linespacing=1.5)
            y -= 0.028

    y -= 0.015
    ax.add_artist(Line2D([0.06, 0.94], [y + 0.010, y + 0.010],
                         transform=ax.transAxes, color='#ECEFF1', lw=0.8))

    # ── Main Takeaways ────────────────────────────────────────────────────
    y -= 0.005
    ax.text(0.06, y, 'Main Takeaways',
            ha='left', va='top', fontsize=10, fontweight='bold',
            color='#263238', transform=ax.transAxes)
    y -= 0.030

    for bold_label, desc in _parse_takeaways(takeaways_text):
        if bold_label:
            ax.text(0.06, y, f'•  {bold_label}:',
                    ha='left', va='top', fontsize=9.5, fontweight='bold',
                    color='#263238', transform=ax.transAxes)
            y -= 0.028
        for line in textwrap.wrap(desc, width=84):
            ax.text(0.09, y, line, ha='left', va='top', fontsize=9,
                    color='#37474F', transform=ax.transAxes)
            y -= 0.026
        y -= 0.010   # gap between bullets

    # ── Footer ────────────────────────────────────────────────────────────
    ax.text(0.5, 0.025, 'Generated by SpineNpAnalysis  ·  spine_np',
            ha='center', va='center', fontsize=7.5, color='#B0BEC5',
            transform=ax.transAxes)
    ax.text(0.97, 0.025, '1', ha='right', va='center',
            fontsize=8, color='#B0BEC5', transform=ax.transAxes)
    return fig


# ===========================================================================
# Contents page
# ===========================================================================

def _contents_page(figures: list) -> plt.Figure:
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    fig.patch.set_facecolor('white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    ax.add_patch(FancyBboxPatch((0, 0.88), 1, 0.12,
                                transform=ax.transAxes,
                                boxstyle='square,pad=0',
                                facecolor='#ECEFF1', edgecolor='none'))
    ax.text(0.5, 0.94, 'Contents', ha='center', va='center',
            fontsize=20, fontweight='bold', color='#263238',
            transform=ax.transAxes)
    ax.text(0.97, 0.025, '2', ha='right', va='center',
            fontsize=8, color='#B0BEC5', transform=ax.transAxes)
    ax.add_artist(Line2D([0.06, 0.94], [0.87, 0.87],
                         transform=ax.transAxes, color='#CFD8DC', lw=1))

    y = 0.820
    for i, (label, title, _key) in enumerate(figures):
        page_num = _FIG_START_PAGE + i
        if i % 2 == 0:
            ax.add_patch(FancyBboxPatch((0.05, y - 0.022), 0.90, 0.040,
                                        transform=ax.transAxes,
                                        boxstyle='square,pad=0',
                                        facecolor='#F5F5F5', edgecolor='none'))
        ax.text(0.07, y, label, ha='left', va='center',
                fontsize=9, fontweight='bold', color='#546E7A',
                transform=ax.transAxes)
        ax.text(0.23, y, title, ha='left', va='center',
                fontsize=9, color='#263238', transform=ax.transAxes)
        ax.text(0.93, y, str(page_num), ha='right', va='center',
                fontsize=9, color='#90A4AE', transform=ax.transAxes)
        # Dot leader
        ax.annotate('', xy=(0.91, y), xytext=(0.76, y),
                    xycoords='axes fraction', textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='-', color='#CFD8DC',
                                   lw=0.5, linestyle='dotted'))
        y -= 0.055

    return fig


# ===========================================================================
# Zoomed raster  (plain grey-dot, no amplitude colour)
# ===========================================================================

def _add_shank_adjusted_depths(scatter_df: pd.DataFrame,
                                shank_spacing: float = 50.0) -> pd.DataFrame:
    df = scatter_df.copy()
    if 'shank' not in df.columns:
        df['shank_adjusted_depth'] = df['depth_um']
        return df
    shanks   = sorted(df['shank'].unique())
    offsets  = {}
    cum      = 0.0
    for i, sh in enumerate(shanks):
        if i > 0:
            cum += df[df['shank'] == shanks[i - 1]]['depth_um'].max() + shank_spacing
        offsets[sh] = cum
    df['shank_adjusted_depth'] = df.apply(
        lambda r: r['depth_um'] + offsets[r['shank']], axis=1
    )
    return df


def _zoomed_raster_figure(scatter_df: pd.DataFrame,
                           condition_map: dict,
                           conds: list) -> plt.Figure:
    """Three-panel plain raster — 60 s per condition.

    For conditions with two windows (combined gates), the *second* window
    is used to show steady-state activity rather than the transition onset.
    """
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5), sharey=True)
    fig.subplots_adjust(wspace=0.06)

    y_lo = scatter_df['shank_adjusted_depth'].min() - 20
    y_hi = scatter_df['shank_adjusted_depth'].max() + 20

    for ax, cond in zip(axes, conds):
        windows = condition_map.get(cond, [])
        color   = COND_COLORS.get(cond, '#263238')

        if not windows:
            ax.set_title(cond.replace('_', ' ').title(),
                         fontsize=10, fontweight='bold', color=color)
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes, color='#9E9E9E')
            continue

        # Use second window if available (avoids artefacts at gate junction)
        window  = windows[1] if len(windows) > 1 else windows[0]
        t_start = window[0]
        t_end   = t_start + 60.0

        sub = scatter_df[
            (scatter_df['time_sec'] >= t_start) &
            (scatter_df['time_sec'] <  t_end)
        ]

        if sub.empty:
            ax.set_title(cond.replace('_', ' ').title(),
                         fontsize=10, fontweight='bold', color=color)
            ax.text(0.5, 0.5, 'No spikes in window', ha='center',
                    va='center', transform=ax.transAxes, color='#9E9E9E')
            continue

        ax.scatter(
            sub['time_sec'] - t_start,
            sub['shank_adjusted_depth'],
            color='#37474F', s=0.3, alpha=0.55,
            rasterized=True, linewidths=0,
        )
        # Thin colour accent stripe along top edge of each panel
        ax.axhspan(y_hi - (y_hi - y_lo) * 0.018, y_hi,
                   facecolor=color, alpha=0.22, linewidth=0)

        ax.set_xlim(0, 60)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel('Time within window (s)', fontsize=9)
        ax.set_title(cond.replace('_', ' ').title(),
                     fontsize=10, fontweight='bold', color=color, pad=6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[0].set_ylabel('Depth  (µm, shank-adjusted)', fontsize=9)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)

    fig.tight_layout()
    return fig


# ===========================================================================
# Heatmap per shank
# ===========================================================================

def _heatmap_per_shank(fr_df: pd.DataFrame,
                        condition_order: list,
                        min_firing_rate: float = 0.0) -> plt.Figure:
    shanks = sorted(fr_df['shank'].dropna().unique())
    n      = len(shanks)

    fig, axes = plt.subplots(n, 1, figsize=(6.5, 2.6 * n), sharex=True)
    if n == 1:
        axes = [axes]

    im_ref = None
    for ax, shank in zip(axes, shanks):
        sub = fr_df[fr_df['shank'] == shank]
        pivot = sub.pivot_table(
            index='cluster_id', columns='condition',
            values='firing_rate_hz', aggfunc='mean',
        ).reindex(columns=condition_order)
        if min_firing_rate > 0:
            pivot = pivot[pivot.max(axis=1) >= min_firing_rate]
        if pivot.empty:
            ax.set_yticks([])
            ax.set_ylabel(f'Shank {int(shank)}', fontsize=9)
            continue

        depths = (sub[['cluster_id', 'depth']]
                  .drop_duplicates('cluster_id')
                  .set_index('cluster_id'))
        pivot  = pivot.join(depths).sort_values('depth', ascending=False)
        pivot.pop('depth')

        z = (pivot
             .sub(pivot.mean(axis=1), axis=0)
             .div(pivot.std(axis=1).replace(0, 1), axis=0))

        im = ax.imshow(z.values, aspect='auto', cmap='RdBu_r',
                       vmin=-2, vmax=2, interpolation='none')
        im_ref = im
        ax.set_yticks([])
        ax.set_ylabel(f'Shank {int(shank)}\n(n = {len(pivot)})',
                      fontsize=8.5, rotation=0, labelpad=50, va='center')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[-1].set_xticks(range(len(condition_order)))
    axes[-1].set_xticklabels(
        [c.replace('_', ' ') for c in condition_order], fontsize=10,
    )

    if im_ref is not None:
        # Place colorbar to the right with controlled width so it doesn't
        # overlap the heatmap panels
        cbar = fig.colorbar(im_ref, ax=axes, fraction=0.03, pad=0.18,
                            shrink=0.4, aspect=15)
        cbar.set_label('Z-scored FR', fontsize=8)

    fig.tight_layout()
    return fig


# ===========================================================================
# Classification summary table
# ===========================================================================

def _style_table(table, header_color: str = '#546E7A') -> None:
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.45)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#ECEFF1')
        if row == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color='white', fontweight='bold')
        elif row % 2 == 0:
            cell.set_facecolor('#F5F5F5')
        else:
            cell.set_facecolor('white')


def _classification_table_figure(response_df: pd.DataFrame) -> plt.Figure:
    n_total      = len(response_df)
    classifiable = response_df[
        ~response_df['injury_response'].isin(
            ['newly_active', 'silent_both', 'no_data']
        )
    ]
    n_class = len(classifiable)

    fig = plt.figure(figsize=(7.5, 9.0))
    fig.patch.set_facecolor('white')
    gs = gridspec.GridSpec(3, 1, figure=fig,
                            height_ratios=[1, 1, 1.4],
                            hspace=0.28, top=0.96, bottom=0.03)

    # Injury response
    inj_cats = ['increased', 'decreased', 'unchanged', 'newly_active', 'silent_both']
    inj_rows = [
        [c.replace('_', ' ').title(),
         str(int((response_df['injury_response'] == c).sum())),
         f"{100*(response_df['injury_response']==c).sum()/n_total:.1f}%"]
        for c in inj_cats
    ]
    ax1 = fig.add_subplot(gs[0])
    ax1.set_axis_off()
    ax1.set_title('Injury Response', fontsize=10, fontweight='bold',
                  pad=6, loc='left', color='#263238')
    _style_table(ax1.table(cellText=inj_rows,
                            colLabels=['Category', 'N units', '% of all units'],
                            loc='center', cellLoc='center'),
                 '#EF5350')

    # Drug response
    drg_cats = ['recovered', 'partial', 'unchanged', 'further_changed']
    drg_rows = [
        [c.replace('_', ' ').title(),
         str(int((classifiable['drug_response'] == c).sum())),
         f"{100*(classifiable['drug_response']==c).sum()/n_class:.1f}%"
         if n_class else '0.0%']
        for c in drg_cats
    ]
    ax2 = fig.add_subplot(gs[1])
    ax2.set_axis_off()
    ax2.set_title(f'Drug Response  (n = {n_class} classifiable units)',
                  fontsize=10, fontweight='bold', pad=6, loc='left', color='#263238')
    _style_table(ax2.table(cellText=drg_rows,
                            colLabels=['Category', 'N units', '% of classifiable'],
                            loc='center', cellLoc='center'),
                 '#42A5F5')

    # Cross-tabulation
    cross = pd.crosstab(
        classifiable['injury_response'], classifiable['drug_response'],
        dropna=False,
    ).reindex(
        index=[c for c in ['decreased', 'unchanged', 'increased']
               if c in classifiable['injury_response'].values],
        columns=[c for c in drg_cats
                 if c in classifiable['drug_response'].values],
        fill_value=0,
    )
    col_labels = ['Injury  ╲  Drug'] + [c.replace('_', ' ').title()
                                              for c in cross.columns]
    cross_data = [
        [idx.replace('_', ' ').title()] + [str(v) for v in row]
        for idx, row in zip(cross.index, cross.values)
    ]
    ax3 = fig.add_subplot(gs[2])
    ax3.set_axis_off()
    ax3.set_title('Cross-tabulation  (injury x drug response)',
                  fontsize=10, fontweight='bold', pad=6, loc='left', color='#263238')
    _style_table(ax3.table(cellText=cross_data, colLabels=col_labels,
                            loc='center', cellLoc='center'),
                 '#78909C')
    return fig


# ===========================================================================
# Figure 7 — Injury summary (top) + Drug effect panels (bottom)
# ===========================================================================

def _fig7_layout(response_df: pd.DataFrame) -> plt.Figure:
    """Injury summary spanning the top; two drug panels below."""
    fig_inj, _ = plot_injury_summary(
        response_df,
        title='Change in Baseline Firing Rate After Injury',
    )
    fig_drg, _ = plot_drug_effect_summary(response_df)

    img_inj = _fig_to_img(fig_inj, dpi=180)
    img_drg = _fig_to_img(fig_drg, dpi=180)

    fig = plt.figure(figsize=(8.0, 9.5))
    gs  = gridspec.GridSpec(2, 1, figure=fig,
                             height_ratios=[1, 1.3],
                             hspace=0.06,
                             top=0.98, bottom=0.02,
                             left=0.02, right=0.98)

    ax_top = fig.add_subplot(gs[0])
    ax_top.imshow(img_inj, aspect='equal')
    ax_top.set_axis_off()

    ax_bot = fig.add_subplot(gs[1])
    ax_bot.imshow(img_drg, aspect='equal')
    ax_bot.set_axis_off()

    return fig


# ===========================================================================
# Figures 8-9 — Both probe plots on one page
# ===========================================================================

def _combined_probe_figure(response_df: pd.DataFrame) -> plt.Figure:
    """Injury and drug probe plots side by side."""
    fig_inj, _ = plot_response_on_probe(response_df, color_by='injury_response')
    fig_drg, _ = plot_response_on_probe(response_df, color_by='drug_response')

    img_inj = _fig_to_img(fig_inj, dpi=180)
    img_drg = _fig_to_img(fig_drg, dpi=180)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11, 10))
    for ax, img, subtitle in [
        (ax_l, img_inj, 'Injury Response'),
        (ax_r, img_drg, 'Drug Response'),
    ]:
        ax.imshow(img, aspect='equal')
        ax.set_axis_off()
        ax.set_title(subtitle, fontsize=11, fontweight='bold',
                     color='#263238', pad=6)

    fig.tight_layout(pad=0.5)
    return fig


# ===========================================================================
# Figure 1 — Probe layout + example waveforms (combined page)
# ===========================================================================

def _fig1_combined(units_df: pd.DataFrame,
                   channel_map,
                   data_dir,
                   seed: int = 0) -> plt.Figure:
    """Probe schematic (left) with 3 random units highlighted, waveforms (right).

    The three units share colours between the probe dot and the waveform
    trace so the reader can instantly link location to waveform shape.
    """
    data_dir = Path(data_dir)
    rng      = np.random.default_rng(seed)

    # ── Sample 3 units ────────────────────────────────────────────────────
    n_sample = min(3, len(units_df))
    sampled  = units_df.sample(n=n_sample,
                               random_state=int(rng.integers(2**31)))

    # ── Load Kilosort template waveforms ─────────────────────────────────
    templates  = np.load(data_dir / 'templates.npy')     # (n_tmpl, n_t, n_ch)
    spike_clu  = np.load(data_dir / 'spike_clusters.npy').flatten()
    spike_tmpl = np.load(data_dir / 'spike_templates.npy').flatten()

    cluster_to_tmpl: dict[int, int] = {}
    for cid in sampled['cluster_id'].values:
        mask = spike_clu == cid
        if mask.any():
            cluster_to_tmpl[int(cid)] = int(np.bincount(spike_tmpl[mask]).argmax())

    n_ch = templates.shape[2]
    t_ms = np.arange(templates.shape[1]) / 30_000.0 * 1_000.0   # ms

    # ── Depth-section labels (tip / middle / top, per shank) ─────────────
    depth_section_map: dict[int, str] = {}
    for shank, grp in units_df.groupby('sh'):
        depths = grp['depth'].values
        q33, q67 = np.quantile(depths, [1 / 3, 2 / 3])
        for cid, d in zip(grp['cluster_id'].values, depths):
            if d <= q33:
                depth_section_map[int(cid)] = 'tip'
            elif d <= q67:
                depth_section_map[int(cid)] = 'middle'
            else:
                depth_section_map[int(cid)] = 'top'

    # ── Colour assignment ─────────────────────────────────────────────────
    highlight: dict[int, str] = {
        int(row['cluster_id']): _HIGHLIGHT_COLORS[i]
        for i, (_, row) in enumerate(sampled.iterrows())
    }
    highlighted_cids = set(highlight.keys())

    # ── Figure layout: probe left (spans all rows), waveforms right ───────
    fig = plt.figure(figsize=(10, 7.5))
    gs  = gridspec.GridSpec(
        3, 2, figure=fig,
        width_ratios=[1.6, 1],
        height_ratios=[1, 1, 1],
        wspace=0.10, hspace=0.50,
        left=0.04, right=0.97,
        top=0.94, bottom=0.05,
    )
    ax_probe = fig.add_subplot(gs[:, 0])
    wf_axes  = [fig.add_subplot(gs[i, 1]) for i in range(n_sample)]

    # ── Probe schematic ───────────────────────────────────────────────────
    # Shanks are drawn at schematic x = 0, 1, 2 … (avoids aspect-ratio
    # issues from the true ~250 µm inter-shank spacing).
    shanks    = sorted(units_df['sh'].unique())
    max_depth = units_df['depth'].max()
    sh_hw     = 0.22   # half-width of each shank rectangle in schematic units

    for xi, shank in enumerate(shanks):
        shank_units = units_df[units_df['sh'] == shank].copy()
        depth_cnt   = shank_units.groupby('depth').size()

        # Shank outline (plain rectangle — avoids aspect-unit issues of
        # FancyBboxPatch rounding when x and y are in very different scales)
        ax_probe.add_patch(FancyBboxPatch(
            (xi - sh_hw, 0), 2 * sh_hw, max_depth,
            boxstyle='square,pad=0',
            linewidth=0.8, edgecolor='#BDBDBD', facecolor='#F5F5F5', zorder=1,
        ))

        # Background units — muted grey, size scales with co-located count
        bg = shank_units[~shank_units['cluster_id'].isin(highlighted_cids)]
        if not bg.empty:
            s_bg = bg['depth'].map(depth_cnt).fillna(1).values * 20
            ax_probe.scatter(
                np.full(len(bg), xi), bg['depth'],
                s=s_bg, c='#90A4AE', alpha=0.55, zorder=2, edgecolors='none',
            )

        # Highlighted units — coloured, prominent, white ring
        hi = shank_units[shank_units['cluster_id'].isin(highlighted_cids)]
        for _, row in hi.iterrows():
            cid   = int(row['cluster_id'])
            color = highlight[cid]
            ax_probe.scatter(
                xi, row['depth'],
                s=170, c=color, alpha=1.0, zorder=5,
                edgecolors='white', linewidths=2.5,
            )

        ax_probe.text(xi, max_depth * 1.06, f'Shank {int(shank)}',
                      ha='center', va='bottom', fontsize=8.5,
                      fontweight='bold', color='#263238')

    ax_probe.set_xlim(-0.6, len(shanks) - 0.4)
    ax_probe.set_ylim(-max_depth * 0.04, max_depth * 1.12)
    ax_probe.set_ylabel('Depth from tip (µm)', fontsize=9)
    ax_probe.set_xticks([])
    ax_probe.spines['top'].set_visible(False)
    ax_probe.spines['right'].set_visible(False)
    ax_probe.spines['bottom'].set_visible(False)

    legend_els = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#90A4AE',
               markersize=7, label=f'All units  (n = {len(units_df)})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#555',
               markersize=9, markeredgecolor='white', markeredgewidth=2,
               label='Example units'),
    ]
    ax_probe.legend(handles=legend_els, fontsize=8, frameon=False,
                    loc='lower right')

    # ── Waveform panels ───────────────────────────────────────────────────
    for ax_wf, (_, unit) in zip(wf_axes, sampled.iterrows()):
        cid     = int(unit['cluster_id'])
        shank   = int(unit['sh'])
        color   = highlight[cid]
        tmpl_id = cluster_to_tmpl.get(cid)

        if tmpl_id is None:
            ax_wf.set_visible(False)
            continue

        if 'ch' in unit.index and pd.notna(unit['ch']):
            best_ch = min(int(unit['ch']), n_ch - 1)
        else:
            tmpl_all = templates[tmpl_id]
            best_ch  = int(np.argmax(tmpl_all.max(axis=0) - tmpl_all.min(axis=0)))

        waveform = templates[tmpl_id, :, best_ch]
        ax_wf.plot(t_ms, waveform, color=color, linewidth=1.5)

        # 1 ms scale bar — bottom right, in data coordinates
        y_lo, y_hi = ax_wf.get_ylim()
        y_span = y_hi - y_lo
        sb_y   = y_lo + y_span * 0.10
        sb_x1  = t_ms[-1] - 1.0
        ax_wf.plot([sb_x1, t_ms[-1]], [sb_y, sb_y],
                   color=color, linewidth=2.0,
                   solid_capstyle='butt', clip_on=False)
        ax_wf.text((sb_x1 + t_ms[-1]) / 2, sb_y - y_span * 0.04, '1 ms',
                   ha='center', va='top', fontsize=7,
                   color=color, clip_on=False)

        depth_label = depth_section_map.get(cid, '')
        ax_wf.set_title(f'Shank {shank}  ·  {depth_label}',
                        fontsize=9, pad=5, color=color)

        for spine in ax_wf.spines.values():
            spine.set_visible(False)
        ax_wf.set_xticks([])
        ax_wf.set_yticks([])
        ax_wf.grid(False)

    return fig


# ===========================================================================
# Main pipeline
# ===========================================================================

def main() -> None:
    print('=' * 62)
    print('  SpineNp — Experiment Summary PDF')
    print('=' * 62)

    print('\n[1/5]  Loading spike data and channel map ...')
    channel_map           = ChannelMapLoader(CHANNEL_MAP)
    shanks_data, units_df = load_spikes_with_amps(DATA_DIR, UNIT_TYPE)
    scatter_df            = create_df_from_loaded_data(shanks_data)
    scatter_df            = _add_shank_adjusted_depths(scatter_df)

    print('\n[2/5]  Parsing gate boundaries ...')
    gate_boundaries = parse_gate_boundaries(PARENT_DIR, RECORDING_NAME)
    condition_map   = build_condition_map(gate_boundaries, combine=COMBINE)

    print('\n[3/5]  Computing firing rates and classifications ...')
    split       = filter_spikes_by_condition(shanks_data, condition_map,
                                             gate_boundaries)
    fr_df       = compute_firing_rates(split, condition_map)
    response_df = classify_unit_responses(fr_df, min_baseline_rate=MIN_FR)
    pca_result  = compute_population_pca(
        fr_df, condition_order=CONDS, min_firing_rate=MIN_FR,
    )

    n_units     = len(response_df)
    injury_time = condition_map.get('post_injury', [(None, None)])[0][0]
    drug_time   = condition_map.get('post_drug',   [(None, None)])[0][0]

    # Caption lookup — probe_combined falls back to probe_injury
    probe_combined_cap = (FIGURE_CAPTIONS.get('probe_combined')
                          or FIGURE_CAPTIONS.get('probe_injury', ''))
    cap = lambda key: FIGURE_CAPTIONS.get(key, '')

    print(f'\n[4/5]  Generating figures and writing PDF ...')
    print(f'       Output: {OUTPUT_PDF}')

    with PdfPages(OUTPUT_PDF) as pdf:

        # Page 1 — Title
        _save(pdf, _title_page(SUBJECT_ID, EXPERIMENT_SUMMARY, MAIN_TAKEAWAYS))

        # Page 2 — Contents
        _save(pdf, _contents_page(_FIGURES))

        # Figure 1 / Page 3 — Unit locations + example waveforms
        fig = _fig1_combined(units_df, channel_map, DATA_DIR, seed=_WAVEFORM_SEED)
        _save(pdf, _make_figure_page(fig, 'Figure 1',
              'Distribution of Units Along Shanks', cap('unit_locations'), 3))

        # Figure 2 / Page 4 — Full spike raster
        fig, _ = plot_drift_scatter(scatter_df,
                                    injury_time=injury_time,
                                    drug_time=drug_time)
        # Annotate event-line legend inside the figure before embedding
        fig.text(0.5, 0.01,
                 'Black dashed line: time of injury   |   '
                 'Blue dashed line: time of drug application',
                 ha='center', fontsize=7.5, color='#546E7A',
                 transform=fig.transFigure)
        _save(pdf, _make_figure_page(fig, 'Figure 2',
              'Spike Raster Across Recording', cap('spike_raster'), 4))

        # Figure 3 / Page 5 — Zoomed rasters
        fig = _zoomed_raster_figure(scatter_df, condition_map, CONDS)
        _save(pdf, _make_figure_page(fig, 'Figure 3',
              'Zoomed Spike Rasters', cap('zoomed_raster'), 5))

        # Figure 4 / Page 6 — Heatmap per shank
        fig = _heatmap_per_shank(fr_df, CONDS, min_firing_rate=MIN_FR)
        _save(pdf, _make_figure_page(fig, 'Figure 4',
              'Average Firing Rate Across Conditions', cap('heatmap'), 6))

        # Figure 5 / Page 7 — Firing rate landscape
        fig, _ = plot_fr_landscape(fr_df, condition_order=CONDS)
        _save(pdf, _make_figure_page(fig, 'Figure 5',
              'Firing Rate Landscapes', cap('fr_landscape'), 7))

        # Figure 6 / Page 8 — Classification table
        fig = _classification_table_figure(response_df)
        _save(pdf, _make_figure_page(fig, 'Figure 6',
              'Unit Response Classification Summary', cap('classification'), 8))

        # Figure 7 / Page 9 — Injury + Drug summary
        fig = _fig7_layout(response_df)
        _save(pdf, _make_figure_page(fig, 'Figure 7',
              'Injury & Drug Response Summary', cap('response_summary'), 9))

        # Figures 8-9 / Page 10 — Both probe plots
        fig = _combined_probe_figure(response_df)
        _save(pdf, _make_figure_page(fig, 'Figures 8-9',
              'Unit Responses on Probe', probe_combined_cap, 10))

        # Figure 10 / Page 11 — PCA
        fig, _ = plot_population_trajectory(pca_result)
        _save(pdf, _make_figure_page(fig, 'Figure 10',
              'Population State Trajectory (PCA)', cap('pca'), 11))

        # PDF metadata
        d = pdf.infodict()
        d['Title']   = f'Experiment Summary — {SUBJECT_ID}'
        d['Author']  = 'SpineNpAnalysis'
        d['Subject'] = 'Spinal cord Neuropixels recording'

    print(f'\n[5/5]  Done.  PDF saved to:\n       {OUTPUT_PDF}')


if __name__ == '__main__':
    main()
