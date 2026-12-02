
import runpy
import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

output = Path("nandfet/results")
output.mkdir(parents=True, exist_ok=True)

# ==========================================
# Initialize NANDFET
# ==========================================

data = runpy.run_path(
    "nandfet/03_equilibrium.py"
)

solver = data["solver"]

# ==========================================
# Operating conditions
# ==========================================

cases = [
    ("N_ON",  1.0,  1.0),
    ("N_OFF", 1.0, -1.0),
    ("P_OFF", -1.0, 1.0),
    ("P_ON", -1.0, -1.0)
]

results = []

# ==========================================
# Carrier current extraction
# ==========================================

for name, Vpg, Vcg in cases:

    solver.field_snapshot(
        biases={
            "source": 0.0,
            "drain": 0.05,
            "polarity_gate": Vpg,
            "control_gate": Vcg
        }
    )

    # Electron current
    In = float(
        solver._ds.get_contact_current(
            contact="drain",
            equation="ElectronContinuityEquation",
            device=solver._device_name
        )
    )

    # Hole current
    Ip = float(
        solver._ds.get_contact_current(
            contact="drain",
            equation="HoleContinuityEquation",
            device=solver._device_name
        )
    )

    # Total drain current
    Id = In + Ip

    denominator = abs(In) + abs(Ip)

    electron_percent = (
        100 * abs(In) / denominator
        if denominator > 0 else 0
    )

    hole_percent = (
        100 * abs(Ip) / denominator
        if denominator > 0 else 0
    )

    print(f"\n=== {name} ===")
    print(f"VPG = {Vpg} V")
    print(f"VCG = {Vcg} V")
    print(f"Electron current: {In:.6e} A/cm")
    print(f"Hole current: {Ip:.6e} A/cm")
    print(f"Total current: {Id:.6e} A/cm")
    print(f"Electron contribution: {electron_percent:.6f}%")
    print(f"Hole contribution: {hole_percent:.6f}%")

    results.append([
        name, Vpg, Vcg,
        In, Ip, Id,
        electron_percent,
        hole_percent
    ])

# ==========================================
# Save numerical results
# ==========================================

with open(
    output / "carrier_current.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Mode",
        "VPG_V",
        "VCG_V",
        "Electron_Current_A_cm",
        "Hole_Current_A_cm",
        "Total_Current_A_cm",
        "Electron_Percent",
        "Hole_Percent"
    ])

    writer.writerows(results)

# ==========================================
# Generate comparison graphs
# ==========================================

labels = [r[0] for r in results]

electron = np.array([
    abs(r[3]) for r in results
])

hole = np.array([
    abs(r[4]) for r in results
])

total = np.array([
    abs(r[5]) for r in results
])

electron_pct = [r[6] for r in results]
hole_pct = [r[7] for r in results]

x = np.arange(len(labels))
width = 0.25

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5)
)

# Graph 1 - Current comparison

axes[0].bar(
    x - width,
    np.maximum(electron, 1e-30),
    width,
    label="Electron current",
    color="blue"
)

axes[0].bar(
    x,
    np.maximum(hole, 1e-30),
    width,
    label="Hole current",
    color="red"
)

axes[0].bar(
    x + width,
    np.maximum(total, 1e-30),
    width,
    label="Total current",
    color="green"
)

axes[0].set_yscale("log")
axes[0].set_xticks(x, labels)
axes[0].set_ylabel("Current magnitude (A/cm)")
axes[0].set_title("Carrier Current Comparison")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Graph 2 - Carrier contribution

axes[1].bar(
    labels,
    electron_pct,
    label="Electrons",
    color="blue"
)

axes[1].bar(
    labels,
    hole_pct,
    bottom=electron_pct,
    label="Holes",
    color="red"
)

axes[1].set_ylim(0, 100)
axes[1].set_ylabel("Magnitude contribution (%)")
axes[1].set_title("Carrier Dominance")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.suptitle(
    "NANDFET Carrier Transport Analysis"
)

plt.tight_layout()

plt.savefig(
    output / "nandfet_carrier_current.png",
    dpi=300
)

plt.close()
solver.close()

print("\nCarrier current analysis completed.")
print("Results saved in nandfet/results/")
