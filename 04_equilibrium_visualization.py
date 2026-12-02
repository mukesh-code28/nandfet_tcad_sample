
import runpy
import numpy as np
import pyvista as pv
from pathlib import Path

from opentcad.geometry.formats import Material

# ==========================================
# Load NANDFET equilibrium simulation
# ==========================================

print("\nRunning NANDFET equilibrium simulation...")

data = runpy.run_path(
    "nandfet/03_equilibrium.py"
)

solver = data["solver"]

# ==========================================
# Extract actual electrical properties
# ==========================================

solution = solver.snapshot(
    fields=("Potential", "Electrons", "Holes")
)

grid = solution.grid.copy(deep=True)

# Save original simulation results

output = Path("nandfet/results")
output.mkdir(parents=True, exist_ok=True)

grid.save(
    str(output / "nandfet_equilibrium.vtu")
)

print("\nEquilibrium results saved successfully.")

# ==========================================
# Convert geometry to nanometers
# ==========================================

grid.points *= 1000

# Extract silicon region for carrier plots

material_ids = np.asarray(
    solution.material_ids
)

silicon = grid.extract_cells(
    np.where(material_ids == int(Material.SI))[0]
)

# Avoid log(0) during carrier visualization

silicon.point_data["ElectronDensity"] = np.maximum(
    silicon.point_data["Electrons"], 1.0
)

silicon.point_data["HoleDensity"] = np.maximum(
    silicon.point_data["Holes"], 1.0
)

# ==========================================
# Print electrical properties
# ==========================================

print("\n=== EQUILIBRIUM FIELD RESULTS ===")

for field in ["Potential", "Electrons", "Holes"]:

    values = silicon.point_data[field]

    print(f"\n{field}")
    print(f"Minimum: {np.min(values):.6e}")
    print(f"Maximum: {np.max(values):.6e}")
    print(f"Average: {np.mean(values):.6e}")

# ==========================================
# Visualization window
# ==========================================

plotter = pv.Plotter(
    shape=(3, 1),
    window_size=(1400, 1050)
)

plotter.set_background("white", all_renderers=True)

# Draw electrical contact positions

def draw_contacts():

    contacts = [
        ("Source", 0, 20, "gray"),
        ("PG", 25, 65, "green"),
        ("CG", 75, 115, "blue"),
        ("Drain", 120, 140, "gray")
    ]

    for name, start, end, color in contacts:

        line = pv.Line(
            (start, 12, 0),
            (end, 12, 0)
        )

        plotter.add_mesh(
            line,
            color=color,
            line_width=6
        )

        plotter.add_point_labels(
            [[(start + end) / 2, 16, 0]],
            [name],
            font_size=12,
            point_size=0,
            shape_opacity=0,
            text_color="black"
        )

def configure_view():

    draw_contacts()

    plotter.view_xy()
    plotter.enable_parallel_projection()

    plotter.show_bounds(
        xtitle="X (nm)",
        ytitle="Y (nm)",
        show_zaxis=False,
        n_xlabels=8,
        n_ylabels=3,
        font_size=9,
        fmt="%.0f",
        color="black"
    )

# ==========================================
# Plot 1: Electrostatic potential
# ==========================================

plotter.subplot(0, 0)

plotter.add_text(
    "1. Electrostatic Potential",
    font_size=13,
    color="black"
)

plotter.add_mesh(
    grid,
    scalars="Potential",
    cmap="turbo",
    scalar_bar_args={
        "title": "Potential (V)"
    }
)

configure_view()

# ==========================================
# Plot 2: Electron concentration
# ==========================================

plotter.subplot(1, 0)

plotter.add_text(
    "2. Electron Concentration",
    font_size=13,
    color="black"
)

plotter.add_mesh(
    silicon,
    scalars="ElectronDensity",
    cmap="viridis",
    log_scale=True,
    scalar_bar_args={
        "title": "Electrons (cm^-3)"
    }
)

configure_view()

# ==========================================
# Plot 3: Hole concentration
# ==========================================

plotter.subplot(2, 0)

plotter.add_text(
    "3. Hole Concentration",
    font_size=13,
    color="black"
)

plotter.add_mesh(
    silicon,
    scalars="HoleDensity",
    cmap="plasma",
    log_scale=True,
    scalar_bar_args={
        "title": "Holes (cm^-3)"
    }
)

configure_view()

plotter.link_views()

plotter.show(
    screenshot=str(
        output / "nandfet_equilibrium.png"
    )
)
