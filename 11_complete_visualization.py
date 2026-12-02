
import numpy as np
import pyvista as pv
from pathlib import Path

from opentcad.geometry.formats import Material
from opentcad.materials.database import load_material

# ==========================================
# NANDFET COMPLETE VISUALIZATION TOOL
# ==========================================

RESULTS = Path("nandfet/results")

silicon_params = load_material("Si")
Eg = silicon_params.band_structure.Eg_eV_300K

# ==========================================
# Available operating modes
# ==========================================

MODES = {
    "Equilibrium": "Equilibrium_fields.vtu",
    "N_ON": "N_ON_fields.vtu",
    "N_OFF": "N_OFF_fields.vtu",
    "P_OFF": "P_OFF_fields.vtu",
    "P_ON": "P_ON_fields.vtu"
}

BIASES = {
    "Equilibrium": (0.0, 0.0, 0.0),
    "N_ON": (1.0, 1.0, 0.05),
    "N_OFF": (1.0, -1.0, 0.05),
    "P_OFF": (-1.0, 1.0, 0.05),
    "P_ON": (-1.0, -1.0, 0.05)
}

# ==========================================
# Available visualization fields
# ==========================================

FIELDS = {
    "1": "Device structure",
    "2": "Mesh structure",
    "3": "Electrostatic potential",
    "4": "Electron concentration",
    "5": "Hole concentration",
    "6": "Net carrier concentration",
    "7": "Net doping concentration",
    "8": "Electric field magnitude",
    "9": "Electric field X",
    "10": "Electric field Y",
    "11": "Conduction band",
    "12": "Valence band"
}

# ==========================================
# Load actual simulation data
# ==========================================

def load_device(mode):

    path = RESULTS / MODES[mode]

    if not path.exists():
        raise FileNotFoundError(path)

    grid = pv.read(path)

    # Original mesh coordinates are in micrometers.
    # Calculate gradients before converting to nm.

    grid = grid.compute_derivative(
        scalars="Potential",
        gradient="PotentialGradient"
    )

    gradient = grid.point_data["PotentialGradient"]

    # Convert V/um to V/cm
    electric_field = -gradient * 1e4

    grid.point_data["ElectricFieldX"] = electric_field[:, 0]
    grid.point_data["ElectricFieldY"] = electric_field[:, 1]

    grid.point_data["ElectricFieldMagnitude"] = (
        np.linalg.norm(electric_field, axis=1)
    )

    n = grid.point_data["Electrons"]
    p = grid.point_data["Holes"]

    grid.point_data["NetCarrier"] = p - n

    if "Nd" in grid.point_data and "Na" in grid.point_data:

        grid.point_data["NetDoping"] = (
            grid.point_data["Nd"]
            - grid.point_data["Na"]
        )

    potential = grid.point_data["Potential"]

    # Approximate classical energy bands
    grid.point_data["Ec"] = -potential + Eg / 2
    grid.point_data["Ev"] = -potential - Eg / 2

    # Convert geometry from um to nm
    grid.points *= 1000

    # Identify actual materials from stored mesh data
    material_key = next(
        (
            key for key in grid.cell_data.keys()
            if key.lower() in (
                "material_id",
                "material_ids",
                "material",
                "materialid"
            )
        ),
        None
    )

    if material_key is not None:

        silicon_mask = (
            np.asarray(grid.cell_data[material_key])
            == int(Material.SI)
        )

    else:

        # Coordinate fallback for current geometry
        print("Using geometry-based material selection")

        centers = grid.cell_centers().points

        oxide_mask = (
            (centers[:, 1] > 10)
            & (centers[:, 0] > 20)
            & (centers[:, 0] < 120)
        )

        silicon_mask = ~oxide_mask

    grid.cell_data["DisplayMaterial"] = (
        (~silicon_mask).astype(int)
    )

    silicon = grid.extract_cells(
        np.where(silicon_mask)[0]
    )

    silicon.point_data["ElectronDensity"] = np.maximum(
        silicon.point_data["Electrons"], 1.0
    )

    silicon.point_data["HoleDensity"] = np.maximum(
        silicon.point_data["Holes"], 1.0
    )

    return grid, silicon

# ==========================================
# Draw electrical contacts
# ==========================================

def draw_contacts(plotter, mode):

    Vpg, Vcg, Vds = BIASES[mode]

    contacts = [
        ("Source: 0 V", 0, 20, "gray"),
        (f"PG: {Vpg:+g} V", 25, 65, "green"),
        (f"CG: {Vcg:+g} V", 75, 115, "blue"),
        (f"Drain: {Vds:+g} V", 120, 140, "gray")
    ]

    for name, start, end, color in contacts:

        line = pv.Line(
            (start, 12, 0),
            (end, 12, 0)
        )

        plotter.add_mesh(
            line,
            color=color,
            line_width=7
        )

        plotter.add_point_labels(
            [[(start + end) / 2, 17, 0]],
            [name],
            font_size=13,
            point_size=0,
            shape_opacity=0,
            text_color="black"
        )

# ==========================================
# Main visualization function
# ==========================================

def visualize(mode, field):

    grid, silicon = load_device(mode)

    plotter = pv.Plotter(
        window_size=(1500, 750)
    )

    plotter.set_background("white")

    plotter.add_text(
        f"NANDFET | {mode}\n{field}",
        font_size=16,
        color="black"
    )

    configurations = {

        "Electrostatic potential":
            (grid, "Potential", "turbo", False, "V"),

        "Electron concentration":
            (silicon, "ElectronDensity", "viridis",
             True, "cm^-3"),

        "Hole concentration":
            (silicon, "HoleDensity", "plasma",
             True, "cm^-3"),

        "Net carrier concentration":
            (silicon, "NetCarrier", "coolwarm",
             False, "cm^-3"),

        "Net doping concentration":
            (silicon, "NetDoping", "coolwarm",
             False, "cm^-3"),

        "Electric field magnitude":
            (grid, "ElectricFieldMagnitude", "turbo",
             False, "V/cm"),

        "Electric field X":
            (grid, "ElectricFieldX", "coolwarm",
             False, "V/cm"),

        "Electric field Y":
            (grid, "ElectricFieldY", "coolwarm",
             False, "V/cm"),

        "Conduction band":
            (silicon, "Ec", "turbo", False, "eV"),

        "Valence band":
            (silicon, "Ev", "turbo", False, "eV")
    }

    if field in ("Device structure", "Mesh structure"):

        plotter.add_mesh(
            grid,
            scalars="DisplayMaterial",
            preference="cell",
            cmap=["tan", "skyblue"],
            clim=[0, 1],
            categories=True,
            show_scalar_bar=False,
            show_edges=(field == "Mesh structure"),
            edge_color="black",
            line_width=0.5
        )

        plotter.add_legend([
            ["Silicon", "tan"],
            ["SiO2", "skyblue"],
            ["Source/Drain", "gray"],
            ["Polarity gate", "green"],
            ["Control gate", "blue"]
        ])

    else:

        data, scalar, cmap, log, unit = configurations[field]

        if scalar not in data.point_data:
            print(f"Field unavailable: {scalar}")
            plotter.close()
            return

        plotter.add_mesh(
            data,
            scalars=scalar,
            cmap=cmap,
            log_scale=log,
            scalar_bar_args={
                "title": f"{field} ({unit})",
                "vertical": True,
                "title_font_size": 12,
                "label_font_size": 11,
                "fmt": "%.3e"
            }
        )

        values = data.point_data[scalar]

        print("\nField statistics:")
        print("Minimum:", np.min(values))
        print("Maximum:", np.max(values))
        print("Average:", np.mean(values))

    draw_contacts(plotter, mode)

    plotter.view_xy()
    plotter.enable_parallel_projection()

    plotter.show_bounds(
        xtitle="X (nm)",
        ytitle="Y (nm)",
        show_zaxis=False,
        n_xlabels=8,
        n_ylabels=3,
        font_size=10,
        fmt="%.0f",
        color="black"
    )

    plotter.show_axes()

    # Save visualization screenshot

    filename = (
        f"{mode}_{field.replace(' ', '_')}.png"
    )

    plotter.show(
        screenshot=str(RESULTS / filename)
    )

    print("Screenshot saved:", filename)

# ==========================================
# Interactive selection menu
# ==========================================

while True:

    print("\n" + "=" * 50)
    print("NANDFET COMPLETE VISUALIZER")
    print("=" * 50)

    print("\nSelect operating mode:")

    modes = list(MODES.keys())

    for index, name in enumerate(modes, 1):
        print(f"{index}. {name}")

    print("0. Exit")

    choice = input("\nEnter mode number: ").strip()

    if choice == "0":
        break

    if not choice.isdigit():
        print("Invalid selection")
        continue

    index = int(choice) - 1

    if index not in range(len(modes)):
        print("Invalid selection")
        continue

    mode = modes[index]

    while True:

        print(f"\nSelected mode: {mode}")

        print("\nSelect visualization:")

        for key, name in FIELDS.items():
            print(f"{key}. {name}")

        print("0. Change operating mode")

        field_choice = input(
            "\nEnter visualization number: "
        ).strip()

        if field_choice == "0":
            break

        if field_choice not in FIELDS:
            print("Invalid selection")
            continue

        try:

            visualize(
                mode,
                FIELDS[field_choice]
            )

        except Exception as error:

            print("Visualization error:", error)

print("\nNANDFET Visualizer closed.")
