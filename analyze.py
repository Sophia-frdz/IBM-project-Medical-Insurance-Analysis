import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import json

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_PATH   = r"d:\ibmproject\data.csv"
OUT_DIR     = r"d:\ibmproject\charts"
os.makedirs(OUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════
# 1. LOAD
# ══════════════════════════════════════════════════════════════════════════
df = pd.read_csv(DATA_PATH)
original_shape = df.shape

# ══════════════════════════════════════════════════════════════════════════
# 2. CLEAN
# ══════════════════════════════════════════════════════════════════════════
missing_before = df.isnull().sum().to_dict()
duplicates     = int(df.duplicated().sum())
df = df.drop_duplicates()
df = df.dropna()
clean_shape = df.shape

# Encode smoker / sex as boolean for correlation
df['smoker_num'] = (df['smoker'] == 'yes').astype(int)
df['sex_num']    = (df['sex'] == 'male').astype(int)

# ══════════════════════════════════════════════════════════════════════════
# 3. DESCRIPTIVE STATISTICS
# ══════════════════════════════════════════════════════════════════════════
numeric_cols = ['age', 'bmi', 'children', 'charges']
desc = df[numeric_cols].describe().round(2)

# Extra stats
stats_extra = {
    "avg_charges_smoker":    round(df[df.smoker=='yes']['charges'].mean(), 2),
    "avg_charges_nonsmoker": round(df[df.smoker=='no']['charges'].mean(), 2),
    "avg_charges_male":      round(df[df.sex=='male']['charges'].mean(), 2),
    "avg_charges_female":    round(df[df.sex=='female']['charges'].mean(), 2),
    "pct_smoker":            round(100 * (df.smoker=='yes').mean(), 1),
    "pct_male":              round(100 * (df.sex=='male').mean(), 1),
}

corr = df[['age','bmi','children','charges','smoker_num','sex_num']].corr().round(3)

# ══════════════════════════════════════════════════════════════════════════
# 4. CHARTS
# ══════════════════════════════════════════════════════════════════════════
PALETTE = ['#3b82d4','#7c5cd8','#e05c5c','#2ecc9b','#f5a623']

def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    return path

# ── 4a. Distribution of Charges (histogram) ───────────────────────────────
fig, ax = plt.subplots(figsize=(7,4))
ax.hist(df['charges'], bins=40, color=PALETTE[0], edgecolor='white', linewidth=0.4)
ax.set_title('Distribution of Insurance Charges', fontsize=13, fontweight='bold')
ax.set_xlabel('Charges (USD)')
ax.set_ylabel('Count')
ax.grid(axis='y', alpha=0.3)
save(fig, 'charges_hist.png')

# ── 4b. Charges by Smoker Status (box plot) ───────────────────────────────
fig, ax = plt.subplots(figsize=(6,4))
groups = [df[df.smoker=='no']['charges'], df[df.smoker=='yes']['charges']]
bp = ax.boxplot(groups, patch_artist=True, widths=0.5,
                medianprops=dict(color='white', linewidth=2))
for patch, color in zip(bp['boxes'], [PALETTE[0], PALETTE[2]]):
    patch.set_facecolor(color)
ax.set_xticklabels(['Non-Smoker', 'Smoker'])
ax.set_title('Charges by Smoker Status', fontsize=13, fontweight='bold')
ax.set_ylabel('Charges (USD)')
ax.grid(axis='y', alpha=0.3)
save(fig, 'charges_smoker_box.png')

# ── 4c. Age vs Charges (scatter, coloured by smoker) ──────────────────────
fig, ax = plt.subplots(figsize=(7,4))
for status, color, label in [('no', PALETTE[0], 'Non-Smoker'), ('yes', PALETTE[2], 'Smoker')]:
    sub = df[df.smoker==status]
    ax.scatter(sub['age'], sub['charges'], c=color, alpha=0.4, s=18, label=label)
ax.set_title('Age vs Charges (coloured by Smoker)', fontsize=13, fontweight='bold')
ax.set_xlabel('Age')
ax.set_ylabel('Charges (USD)')
ax.legend()
ax.grid(alpha=0.3)
save(fig, 'age_vs_charges.png')

# ── 4d. BMI vs Charges (scatter, coloured by smoker) ─────────────────────
fig, ax = plt.subplots(figsize=(7,4))
for status, color, label in [('no', PALETTE[0], 'Non-Smoker'), ('yes', PALETTE[2], 'Smoker')]:
    sub = df[df.smoker==status]
    ax.scatter(sub['bmi'], sub['charges'], c=color, alpha=0.4, s=18, label=label)
ax.set_title('BMI vs Charges (coloured by Smoker)', fontsize=13, fontweight='bold')
ax.set_xlabel('BMI')
ax.set_ylabel('Charges (USD)')
ax.legend()
ax.grid(alpha=0.3)
save(fig, 'bmi_vs_charges.png')

# ── 4e. Average Charges by Region (bar) ───────────────────────────────────
region_avg = df.groupby('region')['charges'].mean().sort_values(ascending=False).round(2)
fig, ax = plt.subplots(figsize=(7,4))
bars = ax.bar(region_avg.index, region_avg.values, color=PALETTE[:len(region_avg)], edgecolor='white')
ax.set_title('Average Charges by Region', fontsize=13, fontweight='bold')
ax.set_ylabel('Avg Charges (USD)')
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, region_avg.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+100, f'${val:,.0f}',
            ha='center', va='bottom', fontsize=9)
save(fig, 'charges_by_region.png')

# ── 4f. Gender split (pie) ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5,4))
sex_counts = df['sex'].value_counts()
ax.pie(sex_counts, labels=sex_counts.index, autopct='%1.1f%%',
       colors=[PALETTE[0], PALETTE[1]], startangle=90,
       wedgeprops=dict(edgecolor='white', linewidth=1.5))
ax.set_title('Gender Distribution', fontsize=13, fontweight='bold')
save(fig, 'gender_pie.png')

# ── 4g. Charges by Number of Children (bar) ───────────────────────────────
child_avg = df.groupby('children')['charges'].mean().round(2)
fig, ax = plt.subplots(figsize=(6,4))
ax.bar(child_avg.index.astype(str), child_avg.values, color=PALETTE[3], edgecolor='white')
ax.set_title('Average Charges by Number of Children', fontsize=13, fontweight='bold')
ax.set_xlabel('Number of Children')
ax.set_ylabel('Avg Charges (USD)')
ax.grid(axis='y', alpha=0.3)
save(fig, 'charges_by_children.png')

# ── 4h. Correlation heatmap ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6,5))
labels = ['age','bmi','children','charges','smoker','sex']
c_data = corr.values
im = ax.imshow(c_data, cmap='RdYlBu', vmin=-1, vmax=1)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f'{c_data[i,j]:.2f}', ha='center', va='center', fontsize=8,
                color='black' if abs(c_data[i,j]) < 0.6 else 'white')
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title('Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
save(fig, 'correlation_heatmap.png')

# ══════════════════════════════════════════════════════════════════════════
# 5. EXPORT RESULTS AS JSON (for HTML page)
# ══════════════════════════════════════════════════════════════════════════
results = {
    "original_rows":    original_shape[0],
    "original_cols":    original_shape[1],
    "clean_rows":       clean_shape[0],
    "duplicates_removed": duplicates,
    "missing_before":   missing_before,
    "columns":          list(df.columns),
    "desc":             desc.to_dict(),
    "stats_extra":      stats_extra,
    "region_avg":       region_avg.to_dict(),
    "child_avg":        {str(k): v for k,v in child_avg.to_dict().items()},
    "corr":             corr.to_dict(),
}
with open(r"d:\ibmproject\analysis_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("Analysis complete. Charts saved to:", OUT_DIR)
print(f"   Rows: {original_shape[0]} -> {clean_shape[0]} (after cleaning)")
print(f"   Duplicates removed: {duplicates}")
print("   Charts generated: charges_hist, charges_smoker_box, age_vs_charges,")
print("                     bmi_vs_charges, charges_by_region, gender_pie,")
print("                     charges_by_children, correlation_heatmap")
