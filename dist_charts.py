import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

DATA_PATH = r"d:\ibmproject\data.csv"
OUT_DIR   = r"d:\ibmproject\charts"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH).drop_duplicates()

# ── Palette ───────────────────────────────────────────────────────────────
C_NUM = '#3b82d4'   # blue  — numeric
C_CAT = '#7c5cd8'   # purple — categorical
C_TGT = '#2ecc9b'   # green  — target
C_BOX = '#f5a623'   # amber  — box accent
C_BG  = '#161b22'
C_AX  = '#30363d'
C_TXT = '#8b949e'
C_TXT2= '#e6edf3'

def style_ax(ax, title='', xlabel='', ylabel='Count'):
    ax.set_facecolor(C_BG)
    ax.figure.patch.set_facecolor(C_BG)
    ax.set_title(title, color=C_TXT2, fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel, color=C_TXT, fontsize=9)
    ax.set_ylabel(ylabel, color=C_TXT, fontsize=9)
    ax.tick_params(colors=C_TXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(C_AX)
    ax.grid(axis='y', color=C_AX, alpha=0.5, linewidth=0.5)
    ax.grid(axis='x', visible=False)

def save(fig, name):
    fig.savefig(os.path.join(OUT_DIR, name), dpi=130,
                bbox_inches='tight', facecolor=C_BG)
    plt.close(fig)
    print(f"  saved: {name}")

# ══════════════════════════════════════════════════════════════════════════
# NUMERIC COLUMNS  — side-by-side histogram + box plot per column
# ══════════════════════════════════════════════════════════════════════════
numeric_meta = {
    'age':      {'label': 'Age (years)',   'color': C_NUM, 'bins': 25},
    'bmi':      {'label': 'BMI (kg/m²)',   'color': C_NUM, 'bins': 30},
    'children': {'label': 'No. of Children','color':C_NUM, 'bins': 6},
    'charges':  {'label': 'Charges (USD)', 'color': C_TGT, 'bins': 40},
}

for col, meta in numeric_meta.items():
    fig = plt.figure(figsize=(10, 3.8), facecolor=C_BG)
    gs  = gridspec.GridSpec(1, 2, width_ratios=[2, 1], wspace=0.3)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ── Histogram ──
    n, bins, patches = ax1.hist(df[col], bins=meta['bins'],
                                color=meta['color'], edgecolor=C_BG, linewidth=0.4, alpha=0.9)
    # mean / median lines
    mean_v   = df[col].mean()
    median_v = df[col].median()
    ax1.axvline(mean_v,   color='#e05c5c', linewidth=1.4, linestyle='--', label=f'Mean {mean_v:,.1f}')
    ax1.axvline(median_v, color='#f5a623', linewidth=1.4, linestyle=':',  label=f'Median {median_v:,.1f}')
    ax1.legend(fontsize=8, labelcolor=C_TXT, facecolor='#21262d',
               edgecolor=C_AX, framealpha=0.8)
    style_ax(ax1, title=f'{col.upper()} — Histogram', xlabel=meta['label'])

    # ── Box Plot ──
    bp = ax2.boxplot(df[col], patch_artist=True, vert=True, widths=0.5,
                     medianprops=dict(color='#f5a623', linewidth=2),
                     whiskerprops=dict(color=C_TXT, linewidth=1),
                     capprops=dict(color=C_TXT, linewidth=1),
                     flierprops=dict(marker='o', color=meta['color'],
                                     markerfacecolor=meta['color'],
                                     alpha=0.4, markersize=3))
    bp['boxes'][0].set_facecolor(meta['color'])
    bp['boxes'][0].set_alpha(0.7)
    ax2.set_facecolor(C_BG)
    ax2.tick_params(colors=C_TXT, labelsize=8)
    ax2.set_xticklabels([col], color=C_TXT, fontsize=9)
    ax2.set_ylabel(meta['label'], color=C_TXT, fontsize=9)
    ax2.set_title('Box Plot', color=C_TXT2, fontsize=11, fontweight='bold', pad=10)
    for spine in ax2.spines.values():
        spine.set_edgecolor(C_AX)
    ax2.yaxis.grid(color=C_AX, alpha=0.5, linewidth=0.5)
    ax2.set_axisbelow(True)

    # stats annotation
    q1  = df[col].quantile(0.25)
    q3  = df[col].quantile(0.75)
    skew = df[col].skew()
    ann = f"Mean:   {mean_v:>10,.2f}\nMedian: {median_v:>10,.2f}\nQ1:     {q1:>10,.2f}\nQ3:     {q3:>10,.2f}\nSkew:   {skew:>10.3f}"
    ax1.text(0.98, 0.97, ann, transform=ax1.transAxes,
             fontsize=7.5, verticalalignment='top', horizontalalignment='right',
             color=C_TXT, fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#21262d', edgecolor=C_AX, alpha=0.9))

    fig.tight_layout(pad=1.2)
    save(fig, f'dist_{col}.png')

# ══════════════════════════════════════════════════════════════════════════
# CATEGORICAL COLUMNS  — bar chart (count) + horizontal bar (%)
# ══════════════════════════════════════════════════════════════════════════
cat_meta = {
    'sex':    {'label': 'Sex',    'color': C_CAT},
    'smoker': {'label': 'Smoker', 'color': C_CAT},
    'region': {'label': 'Region', 'color': C_CAT},
}

for col, meta in cat_meta.items():
    vc   = df[col].value_counts()
    pct  = df[col].value_counts(normalize=True) * 100

    fig = plt.figure(figsize=(10, 3.8), facecolor=C_BG)
    gs  = gridspec.GridSpec(1, 2, width_ratios=[1.2, 1], wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ── Count bar ──
    bars = ax1.bar(vc.index, vc.values, color=meta['color'],
                   edgecolor=C_BG, linewidth=0.5, alpha=0.88)
    for bar, val in zip(bars, vc.values):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + vc.values.max()*0.01,
                 f'{val:,}', ha='center', va='bottom',
                 fontsize=8, color=C_TXT2)
    style_ax(ax1, title=f'{col.upper()} — Count', xlabel=meta['label'])

    # ── % horizontal bar ──
    colors_map = {
        'sex':    {'male': '#3b82d4', 'female': '#7c5cd8'},
        'smoker': {'yes':  '#e05c5c', 'no':     '#2ecc9b'},
        'region': {r: c for r, c in zip(pct.index,
                   ['#3b82d4','#7c5cd8','#2ecc9b','#f5a623'])},
    }
    bar_colors = [colors_map[col].get(k, meta['color']) for k in pct.index]
    hbars = ax2.barh(pct.index, pct.values, color=bar_colors,
                     edgecolor=C_BG, linewidth=0.5, alpha=0.9)
    for bar, val in zip(hbars, pct.values):
        ax2.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                 f'{val:.1f}%', va='center', fontsize=8, color=C_TXT2)
    ax2.set_facecolor(C_BG)
    ax2.tick_params(colors=C_TXT, labelsize=9)
    ax2.set_xlabel('Share (%)', color=C_TXT, fontsize=9)
    ax2.set_title('Distribution (%)', color=C_TXT2, fontsize=11, fontweight='bold', pad=10)
    for spine in ax2.spines.values():
        spine.set_edgecolor(C_AX)
    ax2.xaxis.grid(color=C_AX, alpha=0.5, linewidth=0.5)
    ax2.yaxis.grid(visible=False)
    ax2.set_xlim(0, pct.values.max() * 1.15)

    fig.tight_layout(pad=1.2)
    save(fig, f'dist_{col}.png')

print("\nAll distribution charts generated.")
