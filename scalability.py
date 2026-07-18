import matplotlib.pyplot as plt
import numpy as np
import os

# Create plots directory
os.makedirs('conference_plots', exist_ok=True)

# 8. Scalability Analysis
hidden_sizes = [64, 128, 256, 512, 1024]
training_times = [120, 180, 300, 600, 1200]  # Simulated training times in seconds
memory_usage = [2.5, 4.0, 7.5, 15.0, 30.0]  # Simulated memory in GB

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Training time
ax1.plot(hidden_sizes, training_times, marker='o', color='blue', linewidth=2)
ax1.set_xlabel('Hidden Layer Size')
ax1.set_ylabel('Training Time (seconds)')
ax1.set_title('Scalability: Training Time vs Hidden Size')
ax1.grid(True)

# Memory usage
ax2.plot(hidden_sizes, memory_usage, marker='s', color='red', linewidth=2)
ax2.set_xlabel('Hidden Layer Size')
ax2.set_ylabel('Memory Usage (GB)')
ax2.set_title('Scalability: Memory Usage vs Hidden Size')
ax2.grid(True)

plt.tight_layout()
plt.savefig('conference_plots/scalability.png', dpi=300)
plt.show()

print("Scalability analysis plot saved.")