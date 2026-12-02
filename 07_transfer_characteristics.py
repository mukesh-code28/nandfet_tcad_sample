
import runpy
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Output directory
output = Path("nandfet/results")
output.mkdir(parents=True, exist_ok=True)

def simulate_transfer(mode, polarity):

    print(f"\n=== {mode} TRANSFER SIMULATION ===")

    # Initialize a fresh device
    data = runpy.run_path(
        "nandfet/03_equilibrium.py"
    )

    solver = data["solver"]

    # Ramp polarity gate and drain voltages
    solver.field_snapshot(
        biases={
            "source": 0.0,
            "drain": polarity * 0.05,
            "polarity_gate": polarity * 1.0,
            "control_gate": 0.0
        }
    )

    # Control gate voltage sweep
    Vcg = np.linspace(
        0.0, polarity * 1.0, 21
    )

    Id = []

    for voltage in Vcg:

        solver._set_contact_voltage(
            "control_gate", float(voltage)
        )

        solver._solve_dc()

        current = solver._get_contact_current(
            "drain"
        )

        Id.append(current)

        print(
            f"{mode}: "
            f"VCG = {voltage:.3f} V, "
            f"ID = {current:.6e} A/cm"
        )

    Id = np.asarray(Id)

    # Save numerical results
    np.savetxt(
        output / f"{mode}_transfer.csv",
        np.column_stack((Vcg, Id, np.abs(Id))),
        delimiter=",",
        header="VCG_V,ID_A_per_cm,Abs_ID_A_per_cm",
        comments=""
    )

    # Endpoint current comparison
    Ion = abs(Id[-1])
    Ioff = abs(Id[0])

    print(f"\n=== {mode} RESULTS ===")
    print(f"Current at final bias: {Ion:.6e} A/cm")
    print(f"Current at zero CG: {Ioff:.6e} A/cm")

    if Ioff > 0:
        print(f"Endpoint ratio: {Ion/Ioff:.6e}")

    # Remove device before creating another
    solver.close()

    return Vcg, np.abs(Id)


# ==========================================
# Perform both simulations
# ==========================================

Vn, In = simulate_transfer("N_type", 1)

Vp, Ip = simulate_transfer("P_type", -1)

# ==========================================
# Plot transfer characteristics
# ==========================================

fig, axes = plt.subplots(
    2, 2, figsize=(12, 8)
)

# N-type linear
axes[0, 0].plot(Vn, In, "bo-")
axes[0, 0].set_title("N-type - Linear")

# N-type logarithmic
axes[0, 1].semilogy(
    Vn, np.maximum(In, 1e-30), "bo-"
)
axes[0, 1].set_title("N-type - Semilog")

# P-type linear
axes[1, 0].plot(Vp, Ip, "ro-")
axes[1, 0].set_title("P-type - Linear")

# P-type logarithmic
axes[1, 1].semilogy(
    Vp, np.maximum(Ip, 1e-30), "ro-"
)
axes[1, 1].set_title("P-type - Semilog")

for ax in axes.flat:

    ax.set_xlabel("Control gate voltage (V)")
    ax.set_ylabel("|Drain current| (A/cm)")
    ax.grid(True, which="both", alpha=0.3)

fig.suptitle(
    "NANDFET Transfer Characteristics"
)

plt.tight_layout()

plt.savefig(
    output / "nandfet_transfer.png",
    dpi=300
)

print("\nTransfer simulation completed.")
print("Results saved in nandfet/results/")

plt.show()
