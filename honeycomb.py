"""Equivalent properties for a regular hexagonal honeycomb core.

The equations are the same Gibson-style equivalent-property relations used
in the original project. Angles are supplied in radians.
"""

import math


def material_property(E, G, rho, wall_thickness, l1, l2, theta):
    """Return the effective orthotropic properties of a hexagonal core.

    Parameters are in SI units:
      E, G          parent-material Young's and shear moduli (Pa)
      rho           parent-material density (kg/m^3)
      wall_thickness honeycomb wall thickness (m)
      l1, l2        inclined and vertical cell-wall lengths (m)
      theta         cell angle (radians)
    """
    values = (E, G, rho, wall_thickness, l1, l2, theta)
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("Honeycomb inputs must be finite numbers.")
    if E <= 0 or G <= 0 or rho <= 0:
        raise ValueError("E, G and density must be positive.")
    if wall_thickness <= 0 or l1 <= 0 or l2 <= 0:
        raise ValueError("Wall thickness and cell lengths must be positive.")
    if not 0 < theta < math.pi / 2:
        raise ValueError("theta must be between 0 and 90 degrees (radians).")

    sin_theta = math.sin(theta)
    cos_theta = math.cos(theta)
    cell_ratio = l2 / l1
    thickness_ratio = wall_thickness / l1
    tan_theta = sin_theta / cos_theta

    E1 = (E * thickness_ratio**3 /
          ((tan_theta**2 + thickness_ratio**2)
           * (cell_ratio + sin_theta) * cos_theta))

    E2 = (E * thickness_ratio**3 * (cell_ratio + sin_theta) /
          ((cos_theta**2
            + (cell_ratio + sin_theta**2) * thickness_ratio**2)
           * cos_theta))

    nu12 = ((1 - thickness_ratio**2) * sin_theta /
            ((tan_theta**2 + thickness_ratio**2)
             * (cell_ratio + sin_theta)))

    G12 = (E * thickness_ratio**3 * (cell_ratio + sin_theta) /
           (cell_ratio**2 * (1 + 2 * cell_ratio) * cos_theta))

    G13 = G * thickness_ratio * cos_theta / (cell_ratio + sin_theta)

    G23 = (G * thickness_ratio / (2 * cos_theta)
           * ((cell_ratio + sin_theta) / (1 + 2 * cell_ratio)
              + (cell_ratio + 2 * sin_theta**2)
              / (2 * (cell_ratio + sin_theta))))

    rho_effective = (rho * thickness_ratio * (1 + cell_ratio) /
                     ((cell_ratio + sin_theta) * cos_theta))

    return E1, E2, G23, G13, G12, nu12, rho_effective
