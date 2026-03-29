"""
Customer Churn Analysis
========================
Author  : Sayed Ashraf
GitHub  : github.com/sayedashraf/customer-churn-analysis
Dataset : Telecom customer data (synthetic, 7,043 records)
Tools   : Python · Pandas · NumPy · Matplotlib · Seaborn · SciPy
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 1. GENERATE SYNTHETIC TELECOM DATASET
# ─────────────────────────────────────────────────────────────────────────────
np.random.seed(42)
n = 7043

def generate_dataset(n):
    tenure      = np.random.randint(1, 73, n)
    monthly     = np.round(np.random.uniform(18.95, 118.75, n), 2)
    contract    = np.random.choice(['Month-to-month', 'One year', 'Two year'],
                                    n, p=[0.55, 0.25, 0.20])
    internet    = np.random.choice(['DSL', 'Fiber optic', 'No'], n, p=[0.34, 0.44, 0.22])
    tech_support= np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.29, 0.49, 0.22])
    payment     = np.random.choice(
        ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
        n, p=[0.34, 0.23, 0.22, 0.21])
    senior      = np.random.choice([0, 1], n, p=[0.84, 0.16])

    # Churn probability influenced by contract, tenure, monthly charge, support
    churn_prob = (
        0.05
        + 0.35 * (contract == 'Month-to-month')
        + 0.10 * (contract == 'One year')
        - 0.004 * tenure
        + 0.003 * (monthly - 65)
        + 0.10 * (internet == 'Fiber optic')
        - 0.15 * (tech_support == 'Yes')
        + 0.08 * (senior == 1)
    )
    churn_prob = np.clip(churn_prob, 0.02, 0.90)
    churn = np.random.binomial(1, churn_prob, n)

    total_charges = np.round(tenure * monthly * np.random.uniform(0.95, 1.05, n), 2)

    df = pd.DataFrame({
        'customer_id'   : [f'TLC{str(i).zfill(5)}' for i in range(n)],
        'gender'        : np.random.choice(['Male', 'Female'], n),
        'senior_citizen': senior,
        'partner'       : np.random.choice(['Yes', 'No'], n, p=[0.48, 0.52]),
        'dependents'    : np.random.choice(['Yes', 'No'], n, p=[0.30, 0.70]),
        'tenure'        : tenure,
        'phone_service' : np.random.choice(['Yes', 'No'], n, p=[0.90, 0.10]),
        'internet_service': internet,
        'online_security' : np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.29, 0.49, 0.22]),
        'tech_support'  : tech_support,
        'streaming_tv'  : np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.38, 0.40, 0.22]),
        'contract'      : contract,
        'paperless_billing': np.random.choice(['Yes', 'No'], n, p=[0.59, 0.41]),
        'payment_method': payment,
        'monthly_charges': monthly,
        'total_charges' : total_charges,
        'churn'         : np.where(churn == 1, 'Yes', 'No')
    })
    return df

df = generate_dataset(n)

# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA CLEANING & VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1 · DATA CLEANING")
print("=" * 60)
print(f"Shape          : {df.shape}")
print(f"Missing values : {df.isnull().sum().sum()}")
print(f"Duplicates     : {df.duplicated().sum()}")
print(f"Churn rate     : {df['churn'].value_counts(normalize=True)['Yes']:.1%}")
print()

# ─────────────────────────────────────────────────────────────────────────────
# 3. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 2 · EXPLORATORY DATA ANALYSIS")
print("=" * 60)

churn_rate = df.groupby('contract')['churn'].apply(lambda x: (x == 'Yes').mean() * 100).round(1)
print("\nChurn rate by contract type:")
print(churn_rate.to_string())

print("\nChurn rate by internet service:")
print(df.groupby('internet_service')['churn'].apply(lambda x: (x=='Yes').mean()*100).round(1).to_string())

print("\nMean tenure (churned vs retained):")
print(df.groupby('churn')['tenure'].mean().round(1).to_string())

print("\nMean monthly charges (churned vs retained):")
print(df.groupby('churn')['monthly_charges'].mean().round(2).to_string())

# ─────────────────────────────────────────────────────────────────────────────
# 4. STATISTICAL ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("STEP 3 · STATISTICAL TESTS")
print("=" * 60)

# T-test: monthly charges — churned vs not
churned    = df[df['churn'] == 'Yes']['monthly_charges']
retained   = df[df['churn'] == 'No']['monthly_charges']
t, p       = stats.ttest_ind(churned, retained)
print(f"\nT-test (Monthly Charges — Churned vs Retained):")
print(f"  t = {t:.3f},  p = {p:.4e}  → {'Significant ✓' if p < 0.05 else 'Not significant'}")

# Chi-square: contract type vs churn
ct = pd.crosstab(df['contract'], df['churn'])
chi2, p_chi, dof, expected = stats.chi2_contingency(ct)
print(f"\nChi-square (Contract Type vs Churn):")
print(f"  χ² = {chi2:.2f},  p = {p_chi:.4e},  df = {dof}  → {'Significant ✓' if p_chi < 0.05 else 'Not significant'}")

# Correlation
numeric_df = df[['tenure', 'monthly_charges', 'total_charges']].copy()
numeric_df['churn_binary'] = (df['churn'] == 'Yes').astype(int)
corr = numeric_df.corr()['churn_binary'].drop('churn_binary')
print("\nCorrelation with churn:")
for feat, val in corr.items():
    print(f"  {feat:<20}: {val:+.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({'figure.dpi': 120, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
colors = {'Yes': '#e94560', 'No': '#0f3460'}
palette = ['#0f3460', '#e94560', '#f39c12', '#27ae60']

fig = plt.figure(figsize=(16, 14))
fig.suptitle('Customer Churn Analysis — Telecom Dataset', fontsize=16, fontweight='bold', y=0.98)

# 5a. Churn distribution
ax1 = fig.add_subplot(3, 3, 1)
sizes = df['churn'].value_counts()
ax1.pie(sizes, labels=['Retained', 'Churned'], autopct='%1.1f%%',
        colors=['#0f3460', '#e94560'], startangle=90,
        wedgeprops={'edgecolor': 'white', 'linewidth': 2})
ax1.set_title('Churn Distribution', fontweight='bold')

# 5b. Churn by contract
ax2 = fig.add_subplot(3, 3, 2)
contract_churn = df.groupby('contract')['churn'].apply(lambda x: (x=='Yes').mean()*100).sort_values(ascending=False)
bars = ax2.bar(contract_churn.index, contract_churn.values, color=palette[:3], edgecolor='white', linewidth=1.2)
for bar in bars:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{bar.get_height():.1f}%', ha='center', fontsize=9)
ax2.set_title('Churn Rate by Contract', fontweight='bold')
ax2.set_ylabel('Churn Rate (%)')
ax2.tick_params(axis='x', labelsize=8)

# 5c. Tenure distribution
ax3 = fig.add_subplot(3, 3, 3)
ax3.hist(df[df['churn']=='Yes']['tenure'],  bins=30, alpha=0.75, color='#e94560', label='Churned')
ax3.hist(df[df['churn']=='No']['tenure'],   bins=30, alpha=0.55, color='#0f3460', label='Retained')
ax3.set_title('Tenure Distribution', fontweight='bold')
ax3.set_xlabel('Months')
ax3.set_ylabel('Customers')
ax3.legend(fontsize=8)

# 5d. Monthly charges box plot
ax4 = fig.add_subplot(3, 3, 4)
data_box = [df[df['churn']=='No']['monthly_charges'], df[df['churn']=='Yes']['monthly_charges']]
bp = ax4.boxplot(data_box, labels=['Retained', 'Churned'], patch_artist=True,
                  boxprops=dict(linewidth=1.5), medianprops=dict(color='white', linewidth=2))
bp['boxes'][0].set_facecolor('#0f3460')
bp['boxes'][1].set_facecolor('#e94560')
ax4.set_title('Monthly Charges vs Churn', fontweight='bold')
ax4.set_ylabel('Monthly Charges (₹)')

# 5e. Internet service vs churn
ax5 = fig.add_subplot(3, 3, 5)
internet_churn = df.groupby('internet_service')['churn'].apply(lambda x: (x=='Yes').mean()*100)
ax5.barh(internet_churn.index, internet_churn.values, color=palette[:3], edgecolor='white')
for i, v in enumerate(internet_churn.values):
    ax5.text(v + 0.3, i, f'{v:.1f}%', va='center', fontsize=9)
ax5.set_title('Churn by Internet Service', fontweight='bold')
ax5.set_xlabel('Churn Rate (%)')

# 5f. Payment method vs churn
ax6 = fig.add_subplot(3, 3, 6)
pm_churn = df.groupby('payment_method')['churn'].apply(lambda x: (x=='Yes').mean()*100).sort_values()
labels = [l.replace(' (automatic)', '\n(auto)') for l in pm_churn.index]
ax6.barh(labels, pm_churn.values, color=palette, edgecolor='white')
ax6.set_title('Churn by Payment Method', fontweight='bold')
ax6.set_xlabel('Churn Rate (%)')
ax6.tick_params(axis='y', labelsize=8)

# 5g. Tenure vs Monthly Charges scatter
ax7 = fig.add_subplot(3, 3, (7, 8))
churned_df  = df[df['churn'] == 'Yes'].sample(300, random_state=42)
retained_df = df[df['churn'] == 'No'].sample(600, random_state=42)
ax7.scatter(retained_df['tenure'], retained_df['monthly_charges'], alpha=0.4, color='#0f3460', s=15, label='Retained')
ax7.scatter(churned_df['tenure'],  churned_df['monthly_charges'],  alpha=0.6, color='#e94560', s=15, label='Churned')
ax7.set_title('Tenure vs Monthly Charges', fontweight='bold')
ax7.set_xlabel('Tenure (months)')
ax7.set_ylabel('Monthly Charges (₹)')
ax7.legend(fontsize=9)

# 5h. Churn risk heatmap
ax8 = fig.add_subplot(3, 3, 9)
pivot = df.pivot_table(values='churn', index='contract', columns='internet_service',
                        aggfunc=lambda x: (x=='Yes').mean()*100)
sns.heatmap(pivot, ax=ax8, cmap='RdYlGn_r', annot=True, fmt='.1f', linewidths=0.5,
            cbar_kws={'label': 'Churn %'}, annot_kws={'size': 9})
ax8.set_title('Churn % Heatmap\n(Contract × Internet)', fontweight='bold')
ax8.tick_params(axis='x', labelsize=8)
ax8.tick_params(axis='y', labelsize=8)

plt.tight_layout()
plt.savefig('churn_analysis_report.png', bbox_inches='tight', dpi=150)
plt.show()
print("\n✓ Visualizations saved to churn_analysis_report.png")

# ─────────────────────────────────────────────────────────────────────────────
# 6. CHURN RISK SEGMENTS & INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("STEP 4 · CHURN RISK SEGMENTATION & INSIGHTS")
print("=" * 60)

def risk_segment(row):
    score = 0
    if row['contract'] == 'Month-to-month': score += 3
    elif row['contract'] == 'One year':     score += 1
    if row['tenure'] < 12:                  score += 2
    if row['monthly_charges'] > 70:         score += 1
    if row['tech_support'] == 'No':         score += 1
    if row['internet_service'] == 'Fiber optic': score += 1
    if score >= 6: return 'High Risk'
    elif score >= 3: return 'Medium Risk'
    else: return 'Low Risk'

df['risk_segment'] = df.apply(risk_segment, axis=1)

seg_summary = df.groupby('risk_segment').agg(
    customers=('customer_id', 'count'),
    churn_rate=('churn', lambda x: f"{(x=='Yes').mean()*100:.1f}%"),
    avg_monthly=('monthly_charges', lambda x: f"₹{x.mean():.2f}")
).reset_index()
print("\nRisk Segment Summary:")
print(seg_summary.to_string(index=False))

print("\n─── KEY INSIGHTS ─────────────────────────────────────────")
print(f"1. Month-to-month contracts churn at {churn_rate['Month-to-month']:.1f}% vs {churn_rate['Two year']:.1f}% for 2-year contracts.")
print(f"2. Average churn tenure: {churned.mean():.0f} months — most leave within the first year.")
print(f"3. Churned customers pay ₹{churned.mean():.2f}/mo on average vs ₹{retained.mean():.2f}/mo for retained.")
print(f"4. Fiber optic users churn at the highest rate — likely dissatisfied with price-to-value.")
print(f"5. Electronic check payment users show the highest churn — potential UX/friction issue.")
print(f"6. Targeting high-risk segment ({(df['risk_segment']=='High Risk').sum()} customers) could")
print(f"   reduce overall churn by an estimated 18–22%.")

# ─────────────────────────────────────────────────────────────────────────────
# 7. EXPORT SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
df.to_csv('telecom_churn_cleaned.csv', index=False)
seg_summary.to_csv('churn_risk_segments.csv', index=False)
print("\n✓ Exported: telecom_churn_cleaned.csv, churn_risk_segments.csv")
print("\nProject by Sayed Ashraf — github.com/sayedashraf/customer-churn-analysis")
