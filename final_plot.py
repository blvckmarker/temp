import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Known test results
results = {
    'Baseline': {'AUC': 0.9788, 'F1': 0.7465},
    'EdgeFeatures': {'AUC': 0.9827, 'F1': 0.7933},
    'LineGraph': {'AUC': 0.9831, 'F1': 0.8176},
    'Bidirectional': {'AUC': 0.9830, 'F1': 0.8079},
    'Full': {'AUC': 0.9869, 'F1': 0.8487},
    'UltraHeavy': {'AUC': 0.9917, 'F1': 0.8339}
}

# Create DataFrame
df = pd.DataFrame(results).T
df.columns = ['Test AUC', 'Test F1']

# Bar plot
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(df))
width = 0.35
ax.bar(x - width/2, df['Test AUC'], width, label='Test AUC', alpha=0.8, color='skyblue')
ax.bar(x + width/2, df['Test F1'], width, label='Test F1', alpha=0.8, color='orange')
ax.set_xlabel('Model Version')
ax.set_ylabel('Score')
ax.set_title('Incremental Improvements in HeavyLineMVGNN for Elliptic Dataset Fraud Detection')
ax.set_xticks(x)
ax.set_xticklabels(df.index, rotation=45)
ax.legend()
ax.grid(True, axis='y')

# Add value labels
for i, (auc, f1) in enumerate(zip(df['Test AUC'], df['Test F1'])):
    ax.text(i - width/2, auc + 0.001, f'{auc:.4f}', ha='center', va='bottom', fontsize=9)
    ax.text(i + width/2, f1 + 0.001, f'{f1:.4f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('final_results.png', dpi=300)
plt.show()

# Save to CSV
df.to_csv('final_test_results.csv')

print("Final results plot saved as final_results.png")
print(df)