
import runpy
import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

from opentcad.geometry.formats import Material
from opentcad.materials.database import load_material

# ==========================================
# Output directory
# ==========================================

output = Path("nandfet/results")
output.mkdir(parents=True, exist_ok=True)

# ==========================================
# Silicon material parameters
# ==========================================

silicon_params = load_material("Si")

Eg = silicon_params.band_structure.Eg_eV_300K
chi = silicon_params.band_structure.electron_affinity_eV

PHI_M = 4.60
PHI_BN = PHI_M - chi
PHI_BP = Eg - PHI_BN

print("\n=== MATERIAL PARAMETERS ===")
print("Bandgap:", Eg, "eV")
print("Electron affinity:", chi, "eV")
print("Electron barrier:", PHI_BN, "eV")
print("Hole barrier:", PHI_BP, "eV")

# ==========================================
# Initialize NANDFET
# ==========================================

data = runpy.run_path(
    "nandfet/03_equilibrium.py"
)

solver = data["solver"]

# ==========================================
# Operating modes
# ==========================================

cases = [
    ("Equilibrium", 0.0, 0.0, 0.0),
    ("N_ON", 1.0, 1.0, 0.05),
    ("N_OFF", 1.0, -1.0, 0.05),
    ("P_OFF", -1.0, 1.0, 0.05),
    ("P_ON", -1.0, -1.0, 0.05)
]

# Sample along the silicon channel
# Dimensions are in micrometers

x_um = np.linspace(0.001, 0.139, 500)

# Silicon thickness = 10 nm
# Cutline is 1 nm below the oxide interface

y_um = 0.009

cut_points = np.column_stack([
    x_um,
    np.full_like(x_um, y_um),
    np.zeros_like(x_um)
])

import pyvista as pv

cutline = pv.PolyData(cut_points)

# ==========================================
# Create figures
# ==========================================

fig, axes = plt.subplots(
    3, 2, figsize=(14, 12)
)

axes = axes.flatten()

all_results = []

# ==========================================
# Energy band extraction
# ==========================================

for index, (name, Vpg, Vcg, Vds) in enumerate(cases):

    print(f"\n=== {name} ===")

    solution = solver.field_snapshot(
        biases={
            "source": 0.0,
            "drain": Vds,
            "polarity_gate": Vpg,
            "control_gate": Vcg
        }
    )

    # Extract silicon region

    material_ids = np.asarray(
        solution.material_ids
    )

    silicon = solution.grid.extract_cells(
        np.where(
            material_ids == int(Material.SI)
        )[0]
    )

    # Interpolate solved potential along cutline

    sampled = cutline.sample(silicon)

    valid = np.asarray(
        sampled.point_data["vtkValidPointMask"],
        dtype=bool
    )

    if not np.all(valid):
        raise RuntimeError(
            f"Invalid cutline samples in {name}"
        )

    potential = np.asarray(
        sampled.point_data["Potential"]
    )

    # Approximate energy bands using
    # the midgap energy as reference

    Ei = -potential
    Ec = Ei + Eg / 2
    Ev = Ei - Eg / 2

    x_nm = x_um * 1000

    # Save energy band data

    np.savetxt(
        output / f"{name}_energy_band.csv",
        np.column_stack([
            x_nm, potential, Ec, Ev, Ei
        ]),
        delimiter=",",
        header="X_nm,Potential_V,Ec_eV,Ev_eV,Ei_eV",
        comments=""
    )

    # Save actual solution fields

    solution.grid.save(
        str(output / f"{name}_fields.vtu")
    )

    # Plot individual energy band diagram

    ax = axes[index]

    ax.plot(
        x_nm, Ec,
        color="blue",
        label="Conduction band Ec"
    )

    ax.plot(
        x_nm, Ev,
        color="red",
        label="Valence band Ev"
    )

    ax.plot(
        x_nm, Ei,
        color="gray",
        linestyle="--",
        label="Approx. midgap"
    )

    # Mark electrode positions

    ax.axvspan(0, 20, color="gray", alpha=0.10)
    ax.axvspan(25, 65, color="green", alpha=0.10)
    ax.axvspan(75, 115, color="blue", alpha=0.08)
    ax.axvspan(120, 140, color="gray", alpha=0.10)

    ax.set_title(
        f"{name}: PG={Vpg} V, CG={Vcg} V"
    )

    ax.set_xlabel("Position (nm)")
    ax.set_ylabel("Energy (eV)")
    ax.set_xlim(0, 140)

    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Store for comparison

    all_results.append(
        (name, x_nm, Ec, Ev)
    )

    print("Minimum Ec:", np.min(Ec))
    print("Maximum Ec:", np.max(Ec))
    print("Minimum Ev:", np.min(Ev))
    print("Maximum Ev:", np.max(Ev))

# ==========================================
# Combined conduction band comparison
# ==========================================

ax = axes[5]

for name, x_nm, Ec, Ev in all_results:

    ax.plot(
        x_nm, Ec,
        label=name
    )

ax.set_title("Conduction Band Comparison")
ax.set_xlabel("Position (nm)")
ax.set_ylabel("Ec (eV)")
ax.legend()
ax.grid(True, alpha=0.3)

fig.suptitle(
    "NANDFET Energy Band Analysis",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    output / "nandfet_energy_band.png",
    dpi=300
)

plt.close()
solver.close()

print("\nEnergy band analysis completed.")
print("Results saved in nandfet/results/")
