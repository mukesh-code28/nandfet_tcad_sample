
import runpy
import numpy as np
from pathlib import Path
from opentcad.geometry.formats import Material

# ==========================================
# NANDFET - N-type Operation Test
# ==========================================

# Load the equilibrium simulation

data = runpy.run_path(
    "nandfet/03_equilibrium.py"
)

solver = data["solver"]

# ==========================================
# Apply N-type bias conditions
# ==========================================

biases = {
    "source": 0.0,
    "drain": 0.05,
    "polarity_gate": 1.0,
    "control_gate": 1.0
}

print("\n=== P-TYPE BIAS CONDITIONS ===")

for terminal, voltage in biases.items():
    print(f"{terminal}: {voltage} V")

# Solve with gradual voltage ramping

solution = solver.field_snapshot(
    biases=biases,
    fields=("Potential", "Electrons", "Holes")
)

# ==========================================
# Extract terminal currents
# ==========================================

Id = solver._get_contact_current("drain")
Is = solver._get_contact_current("source")

print("\n=== TERMINAL CURRENTS ===")

print(f"Drain current: {Id:.6e} A/cm")
print(f"Source current: {Is:.6e} A/cm")
print(f"Current magnitude: {abs(Id):.6e} A/cm")
print(f"Current imbalance: {abs(Id + Is):.6e} A/cm")

# ==========================================
# Extract silicon carrier concentrations
# ==========================================

material_ids = np.asarray(solution.material_ids)

silicon = solution.grid.extract_cells(
    np.where(material_ids == int(Material.SI))[0]
)

n = silicon.point_data["Electrons"]
p = silicon.point_data["Holes"]

print("\n=== CARRIER CONCENTRATIONS ===")

print(f"Minimum electrons: {np.min(n):.6e} cm^-3")
print(f"Maximum electrons: {np.max(n):.6e} cm^-3")
print(f"Average electrons: {np.mean(n):.6e} cm^-3")

print(f"Minimum holes: {np.min(p):.6e} cm^-3")
print(f"Maximum holes: {np.max(p):.6e} cm^-3")
print(f"Average holes: {np.mean(p):.6e} cm^-3")

ratio = np.mean(p) / max(np.mean(n), 1e-30)

print(f"\nHole-to-electron ratio: {ratio:.6e}")
# ==========================================
# Save simulation results
# ==========================================

output = Path("nandfet/results")
output.mkdir(parents=True, exist_ok=True)

solution.grid.save(
    str(output / "nandfet_p_type.vtu")
)

print("\nP-type bias simulation completed.")
print("Results saved: nandfet/results/nandfet_p_type.vtu")
