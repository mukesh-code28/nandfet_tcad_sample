
from pathlib import Path

from opentcad.geometry.structure import Structure
from opentcad.geometry.formats import Material

# ==========================================
# NANDFET - Initial Device Structure
# All dimensions are in micrometers
# ==========================================

W_SD = 0.020
L_PG = 0.040
L_CG = 0.040
L_GAP = 0.010

T_SI = 0.010
T_OX = 0.002

WIDTH = 0.140
MESH_SIZE = 0.001

WORK_FUNCTION = 4.60

# ==========================================
# Create device geometry
# ==========================================

device = Structure(
    width_um=WIDTH,
    name="NANDFET"
)

# Intrinsic silicon channel

device.add_substrate(
    "channel",
    T_SI,
    Material.SI,
    doping_Na=0.0,
    doping_Nd=0.0
)

# Gate oxide

device.add_layer(
    "oxide",
    T_OX,
    Material.SIO2
)

# Source contact window

device.add_region(
    "source_region",
    0.0, W_SD,
    T_SI, T_SI + T_OX,
    Material.SI
)

# Drain contact window

device.add_region(
    "drain_region",
    WIDTH - W_SD, WIDTH,
    T_SI, T_SI + T_OX,
    Material.SI
)

# ==========================================
# Define electrical contacts
# ==========================================

device.add_contact(
    "source",
    0.0, W_SD,
    "oxide",
    surface="top",
    contact_type="schottky",
    work_function_eV=WORK_FUNCTION
)

device.add_contact(
    "drain",
    WIDTH - W_SD, WIDTH,
    "oxide",
    surface="top",
    contact_type="schottky",
    work_function_eV=WORK_FUNCTION
)

# Polarity gate

device.add_contact(
    "polarity_gate",
    0.025, 0.065,
    "oxide",
    surface="top"
)

# Control gate

device.add_contact(
    "control_gate",
    0.075, 0.115,
    "oxide",
    surface="top"
)

# ==========================================
# Generate mesh
# ==========================================

print("\nBuilding NANDFET structure...")

mesh = device.to_meshfield(
    mesh_size_um=MESH_SIZE
)

print("\nNANDFET mesh generated")
print("Triangles:", mesh.n_cells)
print("Nodes:", mesh.n_points)

print("\nResolved contacts:")

for contact in mesh.contacts:
    print(contact)

import numpy as np

# Retain only nodes on the actual top surface

# ==========================================
# Material-aware electrical contact correction
# ==========================================

import numpy as np

cells = mesh.grid.cells.reshape(-1, 4)[:, 1:]
material_ids = np.asarray(mesh.material_ids)

edge_count = {}
edge_material = {}

# Identify mesh edges and their materials

for triangle, material_id in zip(cells, material_ids):

    a, b, c = map(int, triangle)

    for u, v in [(a, b), (b, c), (c, a)]:

        edge = tuple(sorted((u, v)))

        edge_count[edge] = edge_count.get(edge, 0) + 1
        edge_material[edge] = int(material_id)

# External boundary edges only

boundary_edges = [
    edge for edge, count in edge_count.items()
    if count == 1
]

# Required contact material and horizontal limits

contact_specs = {
    "source":        (Material.SI,   0.000, 0.020),
    "drain":         (Material.SI,   0.120, 0.140),
    "polarity_gate": (Material.SIO2, 0.025, 0.065),
    "control_gate":  (Material.SIO2, 0.075, 0.115)
}

TOP_Y = T_SI + T_OX
TOL = 1e-7

print("\n=== MATERIAL-AWARE CONTACT CORRECTION ===")

for contact in mesh.contacts:

    target_material, xmin, xmax = contact_specs[
        contact.name
    ]

    valid_nodes = set()
    valid_edges = 0

    for edge in boundary_edges:

        if edge_material[edge] != int(target_material):
            continue

        points = mesh.grid.points[list(edge)]

        # Both nodes must lie on the top surface

        if not np.allclose(
            points[:, 1],
            TOP_Y,
            atol=TOL,
            rtol=0.0
        ):
            continue

        # Both nodes must lie inside the contact span

        if not np.all(
            (points[:, 0] >= xmin - TOL) &
            (points[:, 0] <= xmax + TOL)
        ):
            continue

        valid_nodes.update(edge)
        valid_edges += 1

    if valid_edges == 0:
        raise RuntimeError(
            f"No valid boundary edges for {contact.name}"
        )

    # Ensure the solver cannot reconstruct wrong-material
    # edges from the selected contact nodes

    for edge in boundary_edges:

        if set(edge).issubset(valid_nodes):

            if edge_material[edge] != int(target_material):

                raise RuntimeError(
                    f"Mixed material edges in {contact.name}"
                )

    contact.boundary_nodes = np.array(
        sorted(valid_nodes),
        dtype=int
    )

    print(
        f"{contact.name}: "
        f"Material = {target_material.name}, "
        f"Nodes = {len(valid_nodes)}, "
        f"Edges = {valid_edges}"
    )

print("\nMaterial-aware contact correction completed.")

# ==========================================
# Export mesh for visualization
# ==========================================

output = Path("nandfet/results")
output.mkdir(parents=True, exist_ok=True)

mesh.grid.save(
    str(output / "nandfet_mesh.vtu")
)

print("\nMesh saved successfully")
print("File: nandfet/results/nandfet_mesh.vtu")


# Verify electrical contact boundaries


# ==========================================
# Electrical Contact Verification
# ==========================================

from itertools import combinations

print("\n=== CONTACT VERIFICATION ===")

for contact in mesh.contacts:

    ids = contact.boundary_nodes

    print(f"\nContact: {contact.name}")
    print("Contact type:", contact.contact_type)
    print("Number of nodes:", len(ids))
    print("Work function:", contact.work_function_eV)

    if len(ids) > 0:

        points = mesh.grid.points[ids] * 1000

        print("X range (nm):",
              points[:, 0].min(),
              points[:, 0].max())

        print("Y range (nm):",
              points[:, 1].min(),
              points[:, 1].max())

# Check for overlapping contact nodes

print("\n=== CONTACT OVERLAP CHECK ===")

total_overlap = 0

for a, b in combinations(mesh.contacts, 2):

    overlap = (
        set(a.boundary_nodes)
        & set(b.boundary_nodes)
    )

    total_overlap += len(overlap)

    print(
        a.name, "<->", b.name,
        ": Shared nodes =", len(overlap)
    )

if total_overlap == 0:
    print("\nPASS: No overlapping contact nodes.")
else:
    print("\nWARNING: Contact overlap detected.")

