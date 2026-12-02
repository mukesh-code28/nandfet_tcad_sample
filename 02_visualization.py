
import pyvista as pv
import numpy as np

# Load generated mesh
mesh = pv.read("nandfet/results/nandfet_mesh.vtu")

print("Nodes:", mesh.n_points)
print("Cells:", mesh.n_cells)
print("Point data:", list(mesh.point_data.keys()))
print("Cell data:", list(mesh.cell_data.keys()))

# Convert micrometers to nanometers for visualization
mesh.points *= 1000

# Classify material for visualization
centers = mesh.cell_centers().points

x = centers[:, 0]
y = centers[:, 1]

material = np.zeros(mesh.n_cells, dtype=int)

# SiO2 region
oxide = (y > 10) & (x > 20) & (x < 120)

material[oxide] = 1

mesh.cell_data["DisplayMaterial"] = material

# Create visualization window
plotter = pv.Plotter(
    shape=(2, 1),
    window_size=(1400, 900)
)

def draw_contacts():

    contacts = [
        ("Source", 0, 20, "gray"),
        ("PG", 20, 65, "green"),
        ("CG", 75, 120, "blue"),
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
            line_width=8
        )

        plotter.add_point_labels(
            [[(start + end) / 2, 16, 0]],
            [name],
            font_size=15,
            point_size=0,
            shape_opacity=0
        )

def draw_device(show_edges):

    plotter.add_mesh(
        mesh,
        scalars="DisplayMaterial",
        cmap=["tan", "skyblue"],
        categories=True,
        show_scalar_bar=False,
        show_edges=show_edges,
        edge_color="black",
        line_width=0.5
    )

    draw_contacts()

    plotter.add_legend([
        ["Silicon", "tan"],
        ["SiO2", "skyblue"],
        ["Schottky contacts", "gray"],
        ["Polarity gate", "green"],
        ["Control gate", "blue"]
    ])

    plotter.view_xy()
    plotter.enable_parallel_projection()

    plotter.show_bounds(
    xtitle="X (nm)",
    ytitle="Y (nm)",
    show_zaxis=False,
    fmt="%.0f",
    font_size=10,
    n_xlabels=8,
    n_ylabels=3
)

    plotter.show_axes()

# Structure view
plotter.subplot(0, 0)
plotter.add_text("NANDFET Device Structure", font_size=15)
draw_device(False)

# Mesh view
plotter.subplot(1, 0)
plotter.add_text("NANDFET Mesh Structure", font_size=15)
draw_device(True)

plotter.link_views()
plotter.show()

