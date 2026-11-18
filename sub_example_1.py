#!/usr/bin/env python3
"""Tests for IncompressiblePlate (subsonic, M < 0.3, potential flow).

Same honeycomb sandwich plate as example1_1, clamped on all four edges by
penalty springs. Requires `IncompressiblePlate` to be defined in the plate
module and exported in `__all__` (so that `plate.IncompressiblePlate` works).

Tests
-----
1. check_integral : the 1/r quadrature reproduces a known closed-form value
2. check_matrices : sanity checks on the added mass / damping / stiffness
3. added_mass     : frequencies with and without the air (U = 0)
4. convergence    : first frequency against number of basis functions
5. velocity_sweep : frequencies and damping against airflow speed
"""

import os
import time
import numpy as np
import scipy.linalg as la
import plate
import honeycomb
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl_fontpath = mpl.get_data_path() + '/fonts/ttf/STIXGeneral.ttf'
mpl_fontprop = mpl.font_manager.FontProperties(fname=mpl_fontpath)
plt.rc('font', family='STIXGeneral', weight='normal', size=11)
plt.rc('mathtext', fontset='stix')

DPI = 300
FIG_PREFIX = 'figures/example_incompressible_'
ORDER = 8            # M = N. Increase for accuracy (cost grows quickly).
MACH_LIMIT = 0.3


class cv1:
    """Constants (same as example1_1)."""
    # Geometry of the plate
    L1 = 300e-3
    L2 = 300e-3
    h0 = 1e-3
    h1 = 8e-3
    h2 = 1e-3
    _z = np.array([0, h0, h1, h2])
    # workaround, see https://stackoverflow.com/questions/13905741
    def z(_z):
        h = 0
        return [h := h + i for i in _z] - h / 2
    z = z(_z)

    # material properties
    nu = 0.33                   # Poisson's ratio
    E = 70e9                    # Young's modulus
    G = E / (2 * (1 + nu))      # Shear modulus
    rho = 2710                  # density

    # geometry properties for the honeycomb core
    t = 0.2e-3                  # Thickness
    # DO NOT CONFUSE WITH `L1` and `L2`!
    l1 = 3e-3
    l2 = 3e-3
    theta = 30 / 180 * np.pi


aluminium = plate.Material(cv1.E, cv1.E, cv1.G, cv1.G, cv1.G, cv1.nu, cv1.rho)
honeycomb_property = honeycomb.material_property(cv1.E, cv1.G, cv1.rho,
                                                 cv1.t, cv1.l1, cv1.l2,
                                                 cv1.theta)
honeycomb_material = plate.Material(*honeycomb_property)
profile = plate.Profile([aluminium, honeycomb_material, aluminium],
                        [0, 0, 0], cv1.z)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_plate(order, velocity=None):
    """Clamped honeycomb plate, optionally with airflow of given speed."""
    p = plate.IncompressiblePlate(cv1.L1, cv1.L2, order, order, profile)
    basis_x = plate.legendre_basis(50, interval=[0, cv1.L1])
    basis_y = plate.legendre_basis(50, interval=[0, cv1.L2])
    p.set_basis(basis_x, basis_y)
    p.add_spring(1e12, plate.BC_C, x=0)
    #p.add_spring(1e12, plate.BC_C, x=cv1.L1)
    #p.add_spring(1e12, plate.BC_C, y=0)
    #p.add_spring(1e12, plate.BC_C, y=cv1.L2)
    if velocity is not None:
        p.add_airflow(velocity)
    return p


def set_velocity(p, velocity):
    """Replace the airflow of an existing plate (None removes it)."""
    p.reset_airflow()
    if velocity is not None:
        p.add_airflow(velocity)


ZETA_TOL = 1e-3     # flag instability only if Re(lam)/|lam| > ZETA_TOL; calibrate (step 3)


def eigs_from_matrices(M, C, K, n_modes):
    """Eigenvalues of (M s^2 + C s + K) q = 0 as a first-order system.

    Returns (freq in Hz, damping ratio, max relative real part) where the
    relative real part is Re(lam)/|lam| over the lowest part of the spectrum.
    Positive means growing; values below ~1e-4 are noise-level.
    """
    n = M.shape[0]
    Z, I = np.zeros((n, n)), np.eye(n)
    A = np.block([[Z, I], [-K, -C]])
    B = np.block([[I, Z], [Z, M]])
    lam = la.eig(A, B, right=False)
    lam = lam[np.isfinite(lam)]
    low = lam[np.argsort(np.abs(lam))[:4 * n_modes]]
    max_rel = (low.real / np.abs(low)).max()
    pos = lam[lam.imag > 1e-8 * np.abs(lam).max()]
    pos = pos[np.argsort(pos.imag)][:n_modes]
    freq = pos.imag / (2 * np.pi)
    zeta = -pos.real / np.abs(pos)
    return freq, zeta, max_rel


def complex_modes(p, n_modes):
    return eigs_from_matrices(p.get_M(), p.get_C(), p.get_K(), n_modes)

# def complex_modes(p, n_modes):
#     """Solve (M s^2 + C s + K) q = 0 as a first-order system.

#     Returns (frequency in Hz, damping ratio, max real part of the lowest
#     eigenvalues). A positive real part means the motion grows (unstable).
#     The package's ModalSolver is not used here because the aerodynamic
#     matrices make the eigenvalues complex.
#     """
#     M, C, K = p.get_M(), p.get_C(), p.get_K()
#     n = M.shape[0]
#     Z, I = np.zeros((n, n)), np.eye(n)
#     A = np.block([[Z, I], [-K, -C]])
#     B = np.block([[I, Z], [Z, M]])
#     lam = la.eig(A, B, right=False)
#     lam = lam[np.isfinite(lam)]
#     # stability indicator from the lowest part of the spectrum
#     low = lam[np.argsort(np.abs(lam))[:4 * n_modes]]
#     max_real = low.real.max()
#     # one member of each complex-conjugate pair, sorted by frequency
#     pos = lam[lam.imag > 1e-8 * np.abs(lam).max()]
#     pos = pos[np.argsort(pos.imag)][:n_modes]
#     freq = pos.imag / (2 * np.pi)
#     zeta = -pos.real / np.abs(pos)
#     return freq, zeta, max_real


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def check_integral(order=ORDER):
    """Integrate 1/r over a square, twice (field point and source point).

    For a square of side L the exact value is
    L**3 * (4*ln(1 + sqrt(2)) - 4*(sqrt(2) - 1)/3) = 2.97321 * L**3.
    """
    p = get_plate(order)
    p.initialize()
    W = np.outer(p._quad_x.w, p._quad_y.w)
    total = 0.0
    for i, xp in enumerate(p._quad_x.x):
        for j, yp in enumerate(p._quad_y.x):
            _, _, ws = p._polar_nodes(xp, yp)
            total += W[i, j] * ws.sum()
    exact = (4 * np.log(1 + np.sqrt(2)) - 4 * (np.sqrt(2) - 1) / 3) \
        * cv1.L1 ** 3
    print('1/r integral: computed {:.6g}, exact {:.6g}, rel. error {:.2e}'
          .format(total, exact, abs(total - exact) / exact))


def check_matrices(order=ORDER, velocity=50.0):
    """Basic properties of the added mass, damping and stiffness."""
    p = get_plate(order, velocity)
    p.assemble()
    blk = lambda m: p._block_access(m, 2, 2)
    Ma = blk(p._mass_matrix['airflow'])
    Ca = blk(p._damping_matrix['airflow'])
    Ka = blk(p._stiffness_matrix['airflow'])

    def asym(m):
        return np.linalg.norm(m - m.T) / np.linalg.norm(m)

    min_eig = np.linalg.eigvalsh(0.5 * (Ma + Ma.T)).min()
    print('\nMatrix checks at U = {} m/s'.format(velocity))
    print('  Ma asymmetry (should be ~0)      : {:.2e}'.format(asym(Ma)))
    print('  Ma smallest eigenvalue (> 0)     : {:.3e}'.format(min_eig))
    print('  Ca asymmetry (informative)       : {:.2e}'.format(asym(Ca)))
    print('  Ka asymmetry (should NOT be ~0)  : {:.2e}'.format(asym(Ka)))

    set_velocity(p, 0.0)
    p.assemble()
    Ca0 = blk(p._damping_matrix['airflow'])
    Ka0 = blk(p._stiffness_matrix['airflow'])
    print('  |Ca|, |Ka| at U = 0 (should be 0): {:.1e}, {:.1e}'
          .format(np.abs(Ca0).max(), np.abs(Ka0).max()))


def added_mass(order=ORDER, n_modes=6):
    """Natural frequencies in vacuum and with air at rest (added mass only)."""
    p = get_plate(order)
    f_vac, _, _ = complex_modes(p, n_modes)
    set_velocity(p, 0.0)
    f_air, _, _ = complex_modes(p, n_modes)
    print('\nAdded-mass effect (M = N = {})'.format(order))
    print('mode\tvacuum (Hz)\tair, U=0 (Hz)\tchange (%)')
    for i in range(n_modes):
        print('{}\t{:.5g}\t\t{:.5g}\t\t{:+.3f}'.format(
            i + 1, f_vac[i], f_air[i], 100 * (f_air[i] / f_vac[i] - 1)))


def convergence(orders=(6, 8, 10), velocity=50.0):
    """First two frequencies against the number of basis functions."""
    print('\nConvergence at U = {} m/s'.format(velocity))
    print('M=N\tf1 (Hz)\t\tf2 (Hz)\t\ttime (s)')
    for order in orders:
        t = time.time()
        p = get_plate(order, velocity)
        f, _, _ = complex_modes(p, 2)
        t = time.time() - t
        print('{}\t{:.5g}\t\t{:.5g}\t\t{:.1f}'.format(order, f[0], f[1], t))


def velocity_sweep(order=ORDER, n_modes=4, n_points=11):
    """Frequencies and damping ratios against airflow speed."""
    vmax = 0.99 * MACH_LIMIT * plate.SOUND_SPEED
    velocities = np.linspace(0, vmax, n_points)
    p = get_plate(order)
    freqs, zetas, reals = [], [], []
    for v in velocities:
        set_velocity(p, v)
        f, z, r = complex_modes(p, n_modes)
        freqs.append(f)
        zetas.append(z)
        reals.append(r)
    freqs, zetas = np.array(freqs), np.array(zetas)

    print('\nVelocity sweep (M = N = {})'.format(order))
    # print('U (m/s)\t' + '\t'.join('f{} (Hz)'.format(i + 1)
    #                               for i in range(n_modes))
    #       + '\tmax Re(lambda)')
    # for v, f, r in zip(velocities, freqs, reals):
    #     print('{:.1f}\t'.format(v)
    #           + '\t'.join('{:.5g}'.format(i) for i in f)
    #           + '\t{:.3e}'.format(r))
    # if max(reals) > 1e-6:
    #     print('-> instability found (positive real part).')
    # else:
    #     print('-> no instability in this speed range.')

    print('U (m/s)\t' + '\t'.join('f{} (Hz)'.format(i + 1)
                                  for i in range(n_modes))
          + '\tmax Re/|lam|')
    for v, f, r in zip(velocities, freqs, reals):
        print('{:.1f}\t'.format(v)
              + '\t'.join('{:.5g}'.format(i) for i in f)
              + '\t{:.3e}'.format(r))
    if max(reals) > ZETA_TOL:
        print('-> instability found (relative real part > {}).'.format(ZETA_TOL))
    else:
        print('-> no instability in this speed range '
              '(max relative real part {:.1e}).'.format(max(reals)))


    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.4))
    for i in range(n_modes):
        ax1.plot(velocities, freqs[:, i], label='mode {}'.format(i + 1))
        ax2.plot(velocities, zetas[:, i], label='mode {}'.format(i + 1))
    ax1.set_xlabel('Airflow speed (m/s)')
    ax1.set_ylabel('Frequency (Hz)')
    ax2.set_xlabel('Airflow speed (m/s)')
    ax2.set_ylabel('Damping ratio')
    ax1.legend(fontsize='small')
    fig.tight_layout(pad=0.5)
    os.makedirs('figures', exist_ok=True)
    fig.savefig(FIG_PREFIX + 'sweep.svg')
    return velocities, freqs, zetas


def gain_test(order=ORDER, velocity=50.0, gains=(1, 10, 100, 1e3, 1e4, 1e5)):
    """Noise-floor test: scale the flow-induced C and K by g.

    Noise stays roughly constant as g grows. A real instability makes
    the relative real part grow smoothly and monotonically beyond some g.
    """
    p = get_plate(order, velocity)
    p.assemble()
    M, C, K = p.get_M(), p.get_C(), p.get_K()
    Ca_full = p._damping_matrix['airflow']
    Ka_full = p._stiffness_matrix['airflow']
    print('\nGain test at U = {} m/s'.format(velocity))
    print('gain\tf1 (Hz)\tmax Re/|lam|')
    for g in gains:
        f, _, r = eigs_from_matrices(M, C + (g - 1) * Ca_full,
                                     K + (g - 1) * Ka_full, 4)
        print('{:g}\t{:.5g}\t{:.3e}'.format(g, f[0], r))


if __name__ == '__main__':
    print(honeycomb_property)
    check_integral()
    check_matrices()
    added_mass()
    convergence()
    velocity_sweep()
    gain_test()
    plt.show()
    plt.close('all')