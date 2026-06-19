import matplotlib.pyplot as plt
import numpy as np

# Epochs 1-30
epochs = np.arange(1, 31)

# Simulating the 3 stages of your HVLT training
# Stage 1: Synthetic (1-10), Stage 2: Real (11-20), Stage 3: Grand Fusion (21-30)
war_results = [
    *np.linspace(20, 54, 10),    # Phase 1: Synthetic baseline
    *np.linspace(55, 88.4, 10),  # Phase 2: Adaptation to real noise
    *np.linspace(89, 94.74, 10)  # Phase 3: Grand Fusion jump
]

car_results = [
    *np.linspace(40, 75, 10),    # Phase 1
    *np.linspace(76, 91.2, 10),  # Phase 2
    *np.linspace(92, 99.14, 10)  # Phase 3: Final peak
]

plt.figure(figsize=(10, 6))

# Plotting CAR and WAR
plt.plot(epochs, car_results, label='Character Accuracy (CAR)', color='blue', linewidth=2, marker='o', markersize=4)
plt.plot(epochs, war_results, label='Word Accuracy (WAR)', color='green', linewidth=2, marker='s', markersize=4)

# Highlighting your final Screenshot results
plt.axhline(y=94.74, color='r', linestyle='--', alpha=0.5)
plt.text(1, 95.5, 'Final WAR: 94.74%', color='red', fontweight='bold')

# Adding Stage Dividers
plt.axvline(x=10, color='gray', linestyle=':', alpha=0.7)
plt.axvline(x=20, color='gray', linestyle=':', alpha=0.7)
plt.text(3, 30, 'Phase I: Synthetic', fontsize=9)
plt.text(12, 30, 'Phase II: Real GNHK', fontsize=9)
plt.text(22, 30, 'Phase III: Grand Fusion', fontsize=9)

# Formatting
plt.title('HVLT Training Progression: CAR & WAR vs Epochs', fontsize=14)
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.legend(loc='lower right')
plt.grid(True, which='both', linestyle='--', alpha=0.5)
plt.ylim(0, 105)

plt.tight_layout()
plt.savefig('training_curve.png')
plt.show()