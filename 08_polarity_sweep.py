
import runpy
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

output = Path("nandfet/results")
output.mkdir(parents=True, exist_ok=True)

def polarity_sweep(Vcg, name):

    data = runpy.run_path(
        "nandfet/03_equilibrium.py"
    )

    solver = data["solver"]

    # Establish initial bias
    solver.field_snapshot(
        biases={
            "source": 0.0,
            "drain": 0.05,
            "control_gate": Vcg,
            "polarity_gate": -1.0
        }
    )

    Vpg = np.linspace(-1.0, 1.0, 41)

    Id = []

    for voltage in Vpg:

        solver._set_contact_voltage(
            "polarity_gate", float(voltage)
        )

        solver._solve_dc()

        current = solver._get_contact_current(
            "drain"
        )

        Id.append(current)

        print(
            f"VCG = {Vcg:.2f} V, "
            f"VPG = {voltage:.2f} V, "
            f"ID = {current:.6e} A/cm"
        )

    Id = np.asarray(Id)

    np.savetxt(
        output / f"{name}.csv",
        np.column_stack((Vpg, Id, np.abs(Id))),
        delimiter=",",
        header="VPG_V,ID_A_per_cm,Abs_ID_A_per_cm",
        comments=""
    )

    solver.close()

    return Vpg, np.abs(Id)


# Perform both tests

Vpg1, Id1 = polarity_sweep(
    1.0, "PG_sweep_positive_CG"
)

Vpg2, Id2 = polarity_sweep(
    -1.0, "PG_sweep_negative_CG"
)

# Generate graphs

fig, axes = plt.subplots(
    1, 2, figsize=(12, 5)
)

axes[0].plot(
    Vpg1, Id1, "bo-", label="CG = +1 V"
)

axes[0].plot(
    Vpg2, Id2, "ro-", label="CG = -1 V"
)

axes[0].set_title("Polarity Gate Sweep - Linear")

axes[1].semilogy(
    Vpg1, np.maximum(Id1, 1e-30),
    "bo-", label="CG = +1 V"
)

axes[1].semilogy(
    Vpg2, np.maximum(Id2, 1e-30),
    "ro-", label="CG = -1 V"
)

axes[1].set_title("Polarity Gate Sweep - Semilog")

for ax in axes:

    ax.set_xlabel("Polarity Gate Voltage (V)")
    ax.set_ylabel("|Drain Current| (A/cm)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

fig.suptitle("NANDFET Polarity Gate Characteristics")

plt.tight_layout()

plt.savefig(
    output / "nandfet_polarity_sweep.png",
    dpi=300
)

plt.close()

print("\nPolarity gate sweep completed.")
print("Graph saved in nandfet/results/")
