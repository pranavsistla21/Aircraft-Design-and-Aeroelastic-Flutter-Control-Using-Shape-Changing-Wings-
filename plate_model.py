"""Build the rectangular sandwich plate used by the study.

Keep the plate rectangular and general-purpose. The airflow option is just
one loading case; it is not an aircraft-wing model.
"""

from dataclasses import dataclass, replace
from typing import Optional, Tuple
import numpy as np
import plate
import honeycomb


@dataclass
class PlateSettings:
    # Plate plan dimensions
    length_x: float = 0.30
    length_y: float = 0.30

    # Sandwich thicknesses
    skin_thickness: float = 1.0e-3
    core_thickness: float = 8.0e-3

    # Parent material (aluminium by default)
    youngs_modulus: float = 70e9
    poissons_ratio: float = 0.33
    density: float = 2710.0

    # Honeycomb cell geometry
    wall_thickness: float = 0.20e-3
    cell_l1: float = 3.0e-3
    cell_l2: float = 3.0e-3
    cell_angle_deg: float = 30.0

    # Number of basis functions in each direction. Start small; increase
    # after checking convergence.
    order: int = 5

    # Penalty spring used to represent a clamped edge in this plate solver.
    edge_spring: float = 1.0e10

    # Optional measured / unit-cell-FEA core properties in this order:
    # E1, E2, G23, G13, G12, nu12, density. Leave as None to use the
    # honeycomb equations above.
    core_properties: Optional[Tuple[float, ...]] = None


def build_profile(settings):
    """Create skin/core/skin laminate properties."""
    E = settings.youngs_modulus
    nu = settings.poissons_ratio
    G = E / (2.0 * (1.0 + nu))

    skin = plate.Material(E, E, G, G, G, nu,
                          rho=settings.density, name="Aluminium skin")

    if settings.core_properties is None:
        core_values = honeycomb.material_property(
            E, G, settings.density,
            settings.wall_thickness,
            settings.cell_l1,
            settings.cell_l2,
            np.deg2rad(settings.cell_angle_deg),
        )
    else:
        # This is where measured or unit-cell FEA properties can be entered.
        if len(settings.core_properties) != 7:
            raise ValueError("core_properties must contain 7 values.")
        core_values = settings.core_properties
    core = plate.Material(*core_values, name="Equivalent honeycomb core")

    # Put the middle of the sandwich at z = 0. This avoids the list-minus-
    # float issue in the original example and keeps the laminate symmetric.
    total_thickness = 2 * settings.skin_thickness + settings.core_thickness
    z_bottom = -total_thickness / 2
    z = np.array([
        z_bottom,
        z_bottom + settings.skin_thickness,
        z_bottom + settings.skin_thickness + settings.core_thickness,
        z_bottom + total_thickness,
    ])

    return plate.Profile([skin, core, skin], [0.0, 0.0, 0.0], z)


def _apply_clamped_edges(model, settings):
    """Clamp all four edges (the old example only activated one edge)."""
    k = settings.edge_spring
    # x=0, x=Lx, y=0 and y=Ly; BC_C constrains all five plate DOFs.
    model.add_spring(k, plate.BC_C, x=0.0)
    model.add_spring(k, plate.BC_C, x=settings.length_x)
    model.add_spring(k, plate.BC_C, y=0.0)
    model.add_spring(k, plate.BC_C, y=settings.length_y)


def build_plate(settings=None, airflow_speed=None, pressure=None):
    """Build a rectangular plate.

    airflow_speed=None gives a structural plate.
    airflow_speed=... gives the same plate with the subsonic potential-flow
    terms added. pressure=... gives a plate with uniform transverse pressure.
    """
    settings = settings or PlateSettings()
    profile = build_profile(settings)

    if airflow_speed is not None:
        model = plate.IncompressiblePlate(
            settings.length_x, settings.length_y,
            settings.order, settings.order, profile
        )
    elif pressure is not None:
        model = plate.PressurizedPlate(
            settings.length_x, settings.length_y,
            settings.order, settings.order, profile
        )
    else:
        model = plate.Plate(
            settings.length_x, settings.length_y,
            settings.order, settings.order, profile
        )

    # The Legendre basis is convenient for the rectangular domain. The
    # edge springs enforce the clamped boundary conditions.
    bx = plate.legendre_basis(settings.order,
                              interval=[0, settings.length_x])
    by = plate.legendre_basis(settings.order,
                              interval=[0, settings.length_y])
    model.set_basis(bx, by)
    _apply_clamped_edges(model, settings)

    if airflow_speed is not None:
        model.add_airflow(float(airflow_speed))
    if pressure is not None:
        model.add_pressure(
            lambda x, y: np.full_like(x, float(pressure), dtype=float),
            vectorize=True
        )
    return model


def changed_settings(settings, **changes):
    """Small helper for comparing designs without editing the base settings."""
    return replace(settings, **changes)
