"""Analysis tools for the rectangular sandwich plate.

The functions are kept fairly plain so they are easy to edit for the project.
"""

import csv
from pathlib import Path

import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt

import plate
from plate_model import PlateSettings, build_plate, build_profile, changed_settings


def _positive_frequency_modes(model, number_of_modes=6):
    """Solve K phi = omega^2 M phi and return frequencies in Hz."""
    M = np.asarray(model.get_M(), dtype=float)
    K = np.asarray(model.get_K(), dtype=float)

    # Tiny numerical asymmetry can creep in during integration.
    M = 0.5 * (M + M.T)
    K = 0.5 * (K + K.T)

    eigenvalues = la.eigh(
        K, M,
        subset_by_index=[0, min(number_of_modes - 1, len(M) - 1)],
        check_finite=False,
        eigvals_only=True,
    )
    eigenvalues = eigenvalues[eigenvalues > 0]
    return np.sqrt(eigenvalues) / (2 * np.pi)


def modal_analysis(settings=None, number_of_modes=6):
    """Natural frequencies of the plate without airflow."""
    settings = settings or PlateSettings()
    model = build_plate(settings)
    frequencies = _positive_frequency_modes(model, number_of_modes)
    return frequencies


def _damped_modes(model, number_of_modes=4):
    """Solve the damped quadratic eigenvalue problem.

    M*q_ddot + C*q_dot + K*q = 0

    A positive damping ratio means the mode decays. A negative value means
    the mode grows. This is a stability indicator, not a validated flutter
    prediction until the aerodynamic model has been benchmarked.
    """
    M = np.asarray(model.get_M(), dtype=float)
    C = np.asarray(model.get_C(), dtype=float)
    K = np.asarray(model.get_K(), dtype=float)

    n = M.shape[0]
    zero = np.zeros((n, n))
    identity = np.eye(n)

    # Generalised first-order form: A z = lambda B z
    A = np.block([[zero, identity], [-K, -C]])
    B = np.block([[identity, zero], [zero, M]])

    eigenvalues = la.eigvals(A, B, check_finite=False)
    eigenvalues = eigenvalues[np.isfinite(eigenvalues)]

    # Keep one eigenvalue from each conjugate pair (positive imaginary part).
    scale = max(1.0, np.max(np.abs(eigenvalues)))
    oscillating = eigenvalues[eigenvalues.imag > 1e-9 * scale]
    oscillating = oscillating[np.argsort(oscillating.imag)]
    oscillating = oscillating[:number_of_modes]

    frequencies = oscillating.imag / (2 * np.pi)
    damping_ratios = -oscillating.real / np.maximum(np.abs(oscillating), 1e-30)
    return frequencies, damping_ratios, eigenvalues


def _centre_deflection(model):
    """Read the transverse displacement at the centre from solved DOFs."""
    q = np.linalg.solve(model.get_K(), model.get_F())
    mn = model._MN
    x = model._a / 2
    y = model._b / 2

    bx = np.array([model._basis_x[0][i](x) for i in range(model._M)])
    by = np.array([model._basis_y[0][j](y) for j in range(model._N)])
    values = np.array([
        bx[i] * by[j]
        for i in range(model._M)
        for j in range(model._N)
    ])
    return float(values @ q[2 * mn:3 * mn])


def static_analysis(settings=None, pressure=1000.0):
    """Centre deflection under a uniform transverse pressure (Pa)."""
    settings = settings or PlateSettings()
    model = build_plate(settings, pressure=pressure)
    return _centre_deflection(model)


def _design_cases(base):
    """A small, readable set of geometry changes to compare."""
    return [
        ("Baseline", base),
        ("Thinner cell walls", changed_settings(
            base, wall_thickness=0.15e-3)),
        ("Thicker cell walls", changed_settings(
            base, wall_thickness=0.25e-3)),
        ("Longer cell walls", changed_settings(
            base, cell_l1=3.5e-3, cell_l2=3.5e-3)),
        ("Different cell angle", changed_settings(
            base, cell_angle_deg=40.0)),
        ("Thicker core", changed_settings(
            base, core_thickness=10e-3)),
    ]


def design_comparison(settings=None, number_of_modes=3, make_plot=True):
    """Compare mass, natural frequency and static deflection by design."""
    settings = settings or PlateSettings()
    results = []

    print("\nRECTANGULAR PLATE DESIGN COMPARISON")
    print("-" * 78)
    print("{:<23s} {:>12s} {:>14s} {:>16s}".format(
        "Configuration", "Areal mass", "Mode 1 (Hz)", "Centre defl. (mm)"))
    print("-" * 78)

    for name, case in _design_cases(settings):
        profile = build_profile(case)
        areal_mass = float(profile.I()[0])
        frequencies = modal_analysis(case, number_of_modes)
        deflection = static_analysis(case, pressure=1000.0)

        row = {
            "configuration": name,
            "areal_mass_kg_m2": areal_mass,
            "first_frequency_hz": float(frequencies[0]),
            "centre_deflection_mm": deflection * 1000,
        }
        results.append(row)
        print("{:<23s} {:>12.4f} {:>14.3f} {:>16.6f}".format(
            name, areal_mass, frequencies[0], deflection * 1000))

    output = Path("results")
    output.mkdir(exist_ok=True)
    with (output / "design_comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    if make_plot:
        labels = [r["configuration"] for r in results]
        freq = [r["first_frequency_hz"] for r in results]
        mass = [r["areal_mass_kg_m2"] for r in results]

        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.bar(labels, freq)
        ax.set_ylabel("First natural frequency (Hz)")
        ax.set_title("Rectangular plate: design comparison")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(output / "design_frequency_comparison.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.bar(labels, mass)
        ax.set_ylabel("Areal mass (kg/m²)")
        ax.set_title("Mass comparison")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(output / "design_mass_comparison.png", dpi=180)
        plt.close(fig)

    print("\nSaved results/design_comparison.csv and comparison plots.")
    return results


def validate_model(settings=None, orders=(4, 5, 6)):
    """Basic matrix checks and a simple basis-order convergence check."""
    settings = settings or PlateSettings()
    model = build_plate(settings)
    M = np.asarray(model.get_M())
    K = np.asarray(model.get_K())

    mass_asymmetry = np.linalg.norm(M - M.T) / max(np.linalg.norm(M), 1e-30)
    stiffness_asymmetry = np.linalg.norm(K - K.T) / max(np.linalg.norm(K), 1e-30)
    min_mass_eigenvalue = np.linalg.eigvalsh(0.5 * (M + M.T)).min()

    print("\nMODEL CHECKS")
    print("-" * 55)
    print("Mass matrix relative asymmetry      : {:.3e}".format(mass_asymmetry))
    print("Stiffness matrix relative asymmetry : {:.3e}".format(stiffness_asymmetry))
    print("Smallest mass-matrix eigenvalue     : {:.3e}".format(min_mass_eigenvalue))

    print("\nBASIS-ORDER CHECK")
    print("Order    First natural frequency (Hz)    Change (%)")
    previous = None
    convergence_results = []
    for order in orders:
        case = changed_settings(settings, order=order)
        frequency = modal_analysis(case, number_of_modes=1)[0]
        change = np.nan if previous is None else 100 * (frequency / previous - 1)
        print("{:<8d} {:>26.5f} {:>14}".format(
            order, frequency,
            "--" if previous is None else "{:+.4f}".format(change)))
        convergence_results.append((order, frequency, change))
        previous = frequency

    print("\nCLAMPING SPRING SENSITIVITY")
    print("Spring value       First frequency (Hz)")
    for spring_value in (1e9, 1e10, 1e11):
        case = changed_settings(settings, edge_spring=spring_value)
        frequency = modal_analysis(case, number_of_modes=1)[0]
        print("{:<16.1e} {:>12.5f}".format(spring_value, frequency))

    validate_airflow_matrices(settings)

    print("\nThese are numerical checks, not experimental validation.")
    return {
        "mass_asymmetry": mass_asymmetry,
        "stiffness_asymmetry": stiffness_asymmetry,
        "minimum_mass_eigenvalue": min_mass_eigenvalue,
        "convergence": convergence_results,
    }



def validate_airflow_matrices(settings=None, test_speed=10.0):
    """Quick checks on the optional potential-flow contribution."""
    settings = settings or PlateSettings()
    model = build_plate(settings, airflow_speed=0.0)
    model.assemble()
    mn = model._MN

    def w_block(matrix):
        return matrix[2 * mn:3 * mn, 2 * mn:3 * mn]

    added_mass = w_block(model._mass_matrix["airflow"])
    added_damping = w_block(model._damping_matrix["airflow"])
    added_stiffness = w_block(model._stiffness_matrix["airflow"])

    asymmetry = np.linalg.norm(added_mass - added_mass.T) / max(
        np.linalg.norm(added_mass), 1e-30)
    min_added_mass = np.linalg.eigvalsh(
        0.5 * (added_mass + added_mass.T)).min()

    print("\nSUBSONIC MODEL CHECKS (air at rest)")
    print("Added-mass relative asymmetry : {:.3e}".format(asymmetry))
    print("Smallest added-mass eigenvalue: {:.3e}".format(min_added_mass))
    print("Damping matrix at zero speed  : {:.3e}".format(
        np.max(np.abs(added_damping))))
    print("Stiffness matrix at zero speed: {:.3e}".format(
        np.max(np.abs(added_stiffness))))

    # Now make sure the flow-dependent terms are finite at a small speed.
    model.reset_airflow()
    model.add_airflow(test_speed)
    for name, matrix in (
        ("added mass", model.get_M()),
        ("total damping", model.get_C()),
        ("total stiffness", model.get_K()),
    ):
        if not np.isfinite(matrix).all():
            raise ValueError("{} contains non-finite values.".format(name))
    print("Flow matrices at {:.1f} m/s: finite".format(test_speed))

    return {
        "added_mass_asymmetry": asymmetry,
        "minimum_added_mass_eigenvalue": min_added_mass,
    }

def subsonic_sweep(settings=None, max_speed=80.0, points=9,
                   number_of_modes=4, make_plot=True):
    """Sweep airflow speed over the same rectangular plate.

    The incompressible potential-flow model requires Mach number below 0.3.
    """
    settings = settings or PlateSettings()
    sound_speed = plate.SOUND_SPEED
    if max_speed >= 0.3 * sound_speed:
        raise ValueError("Keep max_speed below 0.3 times the sound speed.")

    model = build_plate(settings, airflow_speed=0.0)
    speeds = np.linspace(0.0, max_speed, points)
    all_frequencies = []
    all_damping = []

    print("\nSUBSONIC AIRFLOW SWEEP")
    print("Speed (m/s) | " + " | ".join(
        "f{} (Hz)".format(i + 1) for i in range(number_of_modes)
    ) + " | " + " | ".join(
        "zeta{}".format(i + 1) for i in range(number_of_modes)
    ))

    for speed in speeds:
        model.reset_airflow()
        model.add_airflow(float(speed))
        frequencies, damping, eigenvalues = _damped_modes(
            model, number_of_modes
        )
        all_frequencies.append(frequencies)
        all_damping.append(damping)

        f_text = " | ".join("{:.2f}".format(v) for v in frequencies)
        z_text = " | ".join("{:+.4e}".format(v) for v in damping)
        print("{:10.2f} | {} | {}".format(speed, f_text, z_text))

    all_frequencies = np.asarray(all_frequencies)
    all_damping = np.asarray(all_damping)

    # Treat tiny damping values as numerical zero. Without this, round-off
    # around zero can look like a flutter crossing even when it is not.
    damping_tolerance = 1.0e-5

    # Only call it a crossing when damping clearly moves from stable to
    # unstable, beyond the numerical tolerance on both sides.
    crossings = []
    for mode in range(min(number_of_modes, all_damping.shape[1])):
        for i in range(1, len(speeds)):
            z0, z1 = all_damping[i - 1, mode], all_damping[i, mode]
            if z0 > damping_tolerance and z1 < -damping_tolerance:
                fraction = z0 / (z0 - z1)
                crossing_speed = speeds[i - 1] + fraction * (
                    speeds[i] - speeds[i - 1])
                crossings.append((crossing_speed, mode + 1))
                break

    if crossings:
        speed, mode = min(crossings)
        print("\nEstimated damping-zero crossing: {:.3f} m/s (mode {}).".format(
            speed, mode))
        print("Treat this as a model result to validate, not a certified flutter speed.")
    else:
        print("\nNo clear damping-zero crossing was found in this sweep.")
        print("Damping within +/- 1e-5 is treated as numerical zero.")
        print("This does not prove the plate is flutter-free outside this range.")

    output = Path("results")
    output.mkdir(exist_ok=True)
    with (output / "subsonic_sweep.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        headings = ["speed_m_s"]
        headings += ["frequency_mode_{}_hz".format(i + 1)
                     for i in range(all_frequencies.shape[1])]
        headings += ["damping_mode_{}".format(i + 1)
                     for i in range(all_damping.shape[1])]
        writer.writerow(headings)
        for i, speed in enumerate(speeds):
            writer.writerow([speed, *all_frequencies[i], *all_damping[i]])

    if make_plot:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for mode in range(all_frequencies.shape[1]):
            axes[0].plot(speeds, all_frequencies[:, mode],
                         marker="o", label="Mode {}".format(mode + 1))
        axes[0].set_xlabel("Airflow speed (m/s)")
        axes[0].set_ylabel("Frequency (Hz)")
        axes[0].legend()

        for mode in range(all_damping.shape[1]):
            axes[1].plot(speeds, all_damping[:, mode],
                         marker="o", label="Mode {}".format(mode + 1))
        axes[1].axhline(0, linestyle="--")
        axes[1].set_xlabel("Airflow speed (m/s)")
        axes[1].set_ylabel("Damping ratio")
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(output / "subsonic_sweep.png", dpi=180)
        plt.close(fig)

    print("Saved results/subsonic_sweep.csv and subsonic_sweep.png.")
    return speeds, all_frequencies, all_damping
