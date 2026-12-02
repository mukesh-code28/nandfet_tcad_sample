
from pathlib import Path
import runpy
import numpy as np

from opentcad.device.solver import DeviceSolver
from opentcad.materials.database import load_material

# ==========================================
# NANDFET Equilibrium Simulation
# ==========================================

print("\nLoading NANDFET structure...")

# Reuse the verified structure and contact definitions
structure_data = runpy.run_path(
    "nandfet/01_structure.py"
)

mesh = structure_data["mesh"]

# ==========================================
# Verify electrical contacts
# ==========================================

expected_contacts = {
    "source",
    "drain",
    "polarity_gate",
    "control_gate"
}

actual_contacts = {
    contact.name for contact in mesh.contacts
}

if actual_contacts != expected_contacts:
    raise RuntimeError("Missing or unexpected contacts")

used_nodes = set()

for contact in mesh.contacts:

    nodes = set(contact.boundary_nodes)

    if not nodes:
        raise RuntimeError(
            f"Empty contact: {contact.name}"
        )

    if used_nodes & nodes:
        raise RuntimeError(
            f"Overlapping contact: {contact.name}"
        )

    used_nodes.update(nodes)

print("\nContact verification successful")

# ==========================================
# Load material properties
# ==========================================

materials = {
    "Silicon": load_material("Si"),
    "SiO2": load_material("SiO2")
}

# ==========================================
# Initialize DEVSIM solver
# ==========================================

print("\nInitializing NANDFET device solver...")

solver = DeviceSolver(
    mesh,
    materials
)

# ==========================================
# Solve thermal equilibrium
# ==========================================

print("\nSolving NANDFET equilibrium...")

solver.solve_equilibrium()

print("\nEquilibrium solved successfully!")

# ==========================================
# Terminal current verification
# ==========================================

print("\n=== EQUILIBRIUM TERMINAL CURRENTS ===")

for terminal in ["source", "drain"]:

    current = solver._get_contact_current(
        terminal
    )

    print(
        f"{terminal}: {current:.6e} A/cm"
    )

print("\nNANDFET equilibrium test completed.")
