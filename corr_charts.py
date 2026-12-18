import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import os

DATA_PATH = r"d:\ibmproject\data.csv"
OUT_DIR   = r"d:\ibmproject\charts"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH).drop_duplicates()
df['smoker_num'] = (df['smoker'] == 'yes').astype(int)
df['sex_num']    = (df['sex'] == 'male').astype(int)

# ── Palette ───────────────────────────────────────────────────────────────
C_NUM  = '#3b82d4'
C_CAT  = '#7c5cd8'
C_TGT  = '#2ecc9b'
C_SMOK = '#e05c5c'
C_NOSMOK = '#3b82d4'
C_BG   = '#161b22'
C_BG2  = '#0d1117'
C_AX   = '#30363d'
C_AX2  = '#21262d'
C_TXT  = '#8b949e'
C_TXT2 = '#e6edf3'
C_AMB  = '#f5a623'

def ax_style(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(C_BG2)
    ax.set_title(title, color=C_TXT2, fontsize=10, fontweight='bold', pad=8)
    ax.set_xlabel(xlabel, color=C_TXT, fontsize=8)
    ax.set_ylabel(ylabel, color=C_TXT, fontsize=8)
    ax.tick_params(colors=C_TXT, labelsize=7.5)
    for s in ax.spines.values(): s.set_edgecolor(C_AX)
    ax.grid(color=C_AX2, alpha=0.6, linewidth=0.4)

def save(fig, name):
    fig.savefig(os.path.join(OUT_DIR, name), dpi=130,
                bbox_inches='tight', facecolor=C_BG)
    plt.close(fig)
    print(f"  saved: {name}")

# ══════════════════════════════════════════════════════════════════════════
# 1. ANNOTATED CORRELATION HEATMAP  (all numeric + encoded categoricals)
# ══════════════════════════════════════════════════════════════════════════
cols  = ['age', 'bmi', 'children', 'smoker_num', 'sex_num', 'charges']
labels= ['age', 'bmi', 'children', 'smoker', 'sex', 'charges']
corr  = df[cols].corr()

fig, ax = plt.subplots(figsize=(7, 5.5), facecolor=C_BG)
ax.set_facecolor(C_BG)
im = ax.imshow(corr.values, cmap='RdYlBu_r', vmin=-1, vmax=1, aspect='auto')

n = len(labels)
ax.set_xticks(range(n)); ax.set_xticklabels(labels, color=C_TXT, fontsize=9, rotation=30, ha='right')
ax.set_yticks(range(n)); ax.set_yticklabels(labels, color=C_TXT, fontsize=9)

for i in range(n):
    for j in range(n):
        v = corr.values[i, j]
        fc = 'white' if abs(v) > 0.55 else C_TXT2
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=9,
                color=fc, fontweight='bold' if abs(v) > 0.4 else 'normal')

cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.04)
cbar.ax.tick_params(colors=C_TXT, labelsize=8)
cbar.outline.set_edgecolor(C_AX)
ax.set_title('Correlation Heatmap — All Variables', color=C_TXT2,
             fontsize=12, fontweight='bold', pad=12)
for s in ax.spines.values(): s.set_edgecolor(C_AX)
ax.tick_params(colors=C_TXT)
fig.tight_layout()
save(fig, 'corr_heatmap.png')

# ══════════════════════════════════════════════════════════════════════════
# 2. CORRELATION BAR CHART  — each variable vs charges
# ══════════════════════════════════════════════════════════════════════════
corr_charges = corr['charges'].drop('charges').sort_values(key=abs, ascending=True)
bar_colors = [C_SMOK if v > 0.3 else C_NUM if v > 0 else C_CAT for v in corr_charges.values]

fig, ax = plt.subplots(figsize=(7, 3.5), facecolor=C_BG)
ax.set_facecolor(C_BG2)
bars = ax.barh(corr_charges.index, corr_charges.values,
               color=bar_colors, edgecolor=C_BG, linewidth=0.5, alpha=0.9, height=0.55)
ax.axvline(0, color=C_AX, linewidth=1)
for bar, val in zip(bars, corr_charges.values):
    xpos = val + (0.012 if val >= 0 else -0.012)
    ha   = 'left' if val >= 0 else 'right'
    ax.text(xpos, bar.get_y() + bar.get_height()/2,
            f'{val:+.3f}', va='center', ha=ha, fontsize=9,
            color=C_TXT2, fontweight='bold')
ax.set_xlim(-0.15, 0.95)
ax.set_title('Correlation with Charges (Target Variable)', color=C_TXT2,
             fontsize=11, fontweight='bold', pad=10)
ax.set_xlabel('Pearson Correlation Coefficient', color=C_TXT, fontsize=9)
ax.tick_params(colors=C_TXT, labelsize=9)
for s in ax.spines.values(): s.set_edgecolor(C_AX)
ax.xaxis.grid(color=C_AX2, alpha=0.6, linewidth=0.4)
ax.yaxis.grid(visible=False)
fig.tight_layout()
save(fig, 'corr_vs_charges.png')

# ══════════════════════════════════════════════════════════════════════════
# 3. SCATTER: AGE vs CHARGES  (coloured by smoker)
# ══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4), facecolor=C_BG)
for status, col, lbl, zord in [('no', C_NOSMOK, 'Non-Smoker', 1), ('yes', C_SMOK, 'Smoker', 2)]:
    sub = df[df.smoker == status]
    ax.scatter(sub['age'], sub['charges'], c=col, alpha=0.35, s=14,
               label=lbl, zorder=zord)
    # trend line
    m, b = np.polyfit(sub['age'], sub['charges'], 1)
    xr = np.linspace(sub['age'].min(), sub['age'].max(), 100)
    ax.plot(xr, m*xr + b, color=col, linewidth=1.8, alpha=0.9)
ax_style(ax, 'Age vs Charges', 'Age (years)', 'Charges (USD)')
ax.legend(fontsize=9, labelcolor=C_TXT2, facecolor='#21262d',
          edgecolor=C_AX, framealpha=0.9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f'${x/1000:.0f}K'))
fig.tight_layout()
save(fig, 'corr_age_charges.png')

# ══════════════════════════════════════════════════════════════════════════
# 4. SCATTER: BMI vs CHARGES  (coloured by smoker)
# ══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4), facecolor=C_BG)
for status, col, lbl, zord in [('no', C_NOSMOK, 'Non-Smoker', 1), ('yes', C_SMOK, 'Smoker', 2)]:
    sub = df[df.smoker == status]
    ax.scatter(sub['bmi'], sub['charges'], c=col, alpha=0.35, s=14,
               label=lbl, zorder=zord)
    m, b = np.polyfit(sub['bmi'], sub['charges'], 1)
    xr = np.linspace(sub['bmi'].min(), sub['bmi'].max(), 100)
    ax.plot(xr, m*xr + b, color=col, linewidth=1.8, alpha=0.9)
ax_style(ax, 'BMI vs Charges', 'BMI (kg/m²)', 'Charges (USD)')
ax.legend(fontsize=9, labelcolor=C_TXT2, facecolor='#21262d',
          edgecolor=C_AX, framealpha=0.9)
ax.axvline(30, color=C_AMB, linewidth=1.2, linestyle='--', alpha=0.7, label='Obesity threshold (30)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f'${x/1000:.0f}K'))
fig.tight_layout()
save(fig, 'corr_bmi_charges.png')

# ══════════════════════════════════════════════════════════════════════════
# 5. BOX: CHARGES by SMOKER  (the strongest relationship)
# ══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6, 4), facecolor=C_BG)
ax.set_facecolor(C_BG2)
groups = [df[df.smoker=='no']['charges'], df[df.smoker=='yes']['charges']]
bp = ax.boxplot(groups, patch_artist=True, widths=0.5,
                medianprops=dict(color='white', linewidth=2.5),
                whiskerprops=dict(color=C_TXT, linewidth=1.2),
                capprops=dict(color=C_TXT, linewidth=1.2),
                flierprops=dict(marker='o', color=C_TXT, markerfacecolor=C_TXT,
                                alpha=0.3, markersize=3))
bp['boxes'][0].set_facecolor(C_NOSMOK); bp['boxes'][0].set_alpha(0.75)
bp['boxes'][1].set_facecolor(C_SMOK);   bp['boxes'][1].set_alpha(0.75)
ax.set_xticklabels(['Non-Smoker', 'Smoker'], color=C_TXT2, fontsize=10)
ax.set_title('Charges by Smoker Status  (r = 0.787)', color=C_TXT2,
             fontsize=11, fontweight='bold', pad=10)
ax.set_ylabel('Charges (USD)', color=C_TXT, fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f'${x/1000:.0f}K'))
ax.tick_params(colors=C_TXT, labelsize=8)
for s in ax.spines.values(): s.set_edgecolor(C_AX)
ax.yaxis.grid(color=C_AX2, alpha=0.5, linewidth=0.4)
# mean annotations
for i, (grp, label) in enumerate(zip(groups, ['Non-Smoker','Smoker']), 1):
    ax.text(i, grp.mean(), f'  μ=${grp.mean()/1000:.1f}K',
            va='center', ha='left', color=C_AMB, fontsize=8.5, fontweight='bold')
fig.tight_layout()
save(fig, 'corr_smoker_charges.png')

# ══════════════════════════════════════════════════════════════════════════
# 6. BOX: CHARGES by REGION
# ══════════════════════════════════════════════════════════════════════════
regions = ['northeast','northwest','southeast','southwest']
region_colors = [C_NUM, C_CAT, C_SMOK, C_TGT]
fig, ax = plt.subplots(figsize=(8, 4), facecolor=C_BG)
ax.set_facecolor(C_BG2)
groups = [df[df.region==r]['charges'] for r in regions]
bp = ax.boxplot(groups, patch_artist=True, widths=0.55,
                medianprops=dict(color='white', linewidth=2),
                whiskerprops=dict(color=C_TXT, linewidth=1),
                capprops=dict(color=C_TXT, linewidth=1),
                flierprops=dict(marker='o', color=C_TXT, markerfacecolor=C_TXT, alpha=0.25, markersize=2.5))
for box, col in zip(bp['boxes'], region_colors):
    box.set_facecolor(col); box.set_alpha(0.75)
ax.set_xticklabels(regions, color=C_TXT2, fontsize=9)
ax.set_title('Charges by Region', color=C_TXT2, fontsize=11, fontweight='bold', pad=10)
ax.set_ylabel('Charges (USD)', color=C_TXT, fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f'${x/1000:.0f}K'))
ax.tick_params(colors=C_TXT, labelsize=8)
for s in ax.spines.values(): s.set_edgecolor(C_AX)
ax.yaxis.grid(color=C_AX2, alpha=0.5, linewidth=0.4)
for i, (grp, r) in enumerate(zip(groups, regions), 1):
    ax.text(i, grp.mean(), f'  μ=${grp.mean()/1000:.1f}K',
            va='center', ha='left', color=C_AMB, fontsize=7.5, fontweight='bold')
fig.tight_layout()
save(fig, 'corr_region_charges.png')

# ══════════════════════════════════════════════════════════════════════════
# 7. VIOLIN: CHARGES by AGE BAND  (shows how age groups differ)
# ══════════════════════════════════════════════════════════════════════════
df['age_band'] = pd.cut(df['age'], bins=[17,25,35,45,55,65],
                        labels=['18-25','26-35','36-45','46-55','56-64'])
bands = ['18-25','26-35','36-45','46-55','56-64']
band_groups = [df[df.age_band==b]['charges'].values for b in bands]

fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=C_BG)
ax.set_facecolor(C_BG2)
parts = ax.violinplot(band_groups, positions=range(1, len(bands)+1),
                      showmedians=True, showextrema=True)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(C_NUM); pc.set_alpha(0.5); pc.set_edgecolor(C_AX)
parts['cmedians'].set_color(C_AMB); parts['cmedians'].set_linewidth(2)
parts['cmins'].set_color(C_TXT); parts['cmaxes'].set_color(C_TXT)
parts['cbars'].set_color(C_TXT); parts['cbars'].set_linewidth(0.8)
ax.set_xticks(range(1, len(bands)+1))
ax.set_xticklabels(bands, color=C_TXT2, fontsize=9)
ax.set_title('Charges by Age Band (Violin Plot)', color=C_TXT2,
             fontsize=11, fontweight='bold', pad=10)
ax.set_ylabel('Charges (USD)', color=C_TXT, fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f'${x/1000:.0f}K'))
ax.tick_params(colors=C_TXT, labelsize=8)
for s in ax.spines.values(): s.set_edgecolor(C_AX)
ax.yaxis.grid(color=C_AX2, alpha=0.5, linewidth=0.4)
for i, (grp, b) in enumerate(zip(band_groups, bands), 1):
    ax.text(i, np.mean(grp), f'  ${np.mean(grp)/1000:.1f}K',
            va='center', ha='left', color=C_AMB, fontsize=7.5, fontweight='bold')
fig.tight_layout()
save(fig, 'corr_age_band_charges.png')

# ══════════════════════════════════════════════════════════════════════════
# 8. GROUPED BAR: AVG CHARGES by SEX × SMOKER
# ══════════════════════════════════════════════════════════════════════════
grp = df.groupby(['sex','smoker'])['charges'].mean().unstack()
fig, ax = plt.subplots(figsize=(7, 4), facecolor=C_BG)
ax.set_facecolor(C_BG2)
x = np.arange(len(grp.index))
w = 0.35
b1 = ax.bar(x - w/2, grp['no'],  width=w, color=C_NOSMOK, alpha=0.85, label='Non-Smoker', edgecolor=C_BG)
b2 = ax.bar(x + w/2, grp['yes'], width=w, color=C_SMOK,   alpha=0.85, label='Smoker',     edgecolor=C_BG)
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+250,
            f'${bar.get_height()/1000:.1f}K', ha='center', va='bottom',
            fontsize=8, color=C_TXT2)
ax.set_xticks(x); ax.set_xticklabels(grp.index, color=C_TXT2, fontsize=10)
ax.set_title('Avg Charges by Sex & Smoker Status', color=C_TXT2,
             fontsize=11, fontweight='bold', pad=10)
ax.set_ylabel('Avg Charges (USD)', color=C_TXT, fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f'${x/1000:.0f}K'))
ax.legend(fontsize=9, labelcolor=C_TXT2, facecolor='#21262d', edgecolor=C_AX)
ax.tick_params(colors=C_TXT, labelsize=8)
for s in ax.spines.values(): s.set_edgecolor(C_AX)
ax.yaxis.grid(color=C_AX2, alpha=0.5, linewidth=0.4)
fig.tight_layout()
save(fig, 'corr_sex_smoker_charges.png')

print("\nAll correlation charts generated.")
