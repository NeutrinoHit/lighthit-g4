"""The light of the stored rows is the light of the continuous slowing down.

Why.  A step of Geant4 ends where a process takes energy from the particle at
one point. The rows must give the velocity before that process at the end of
the step; otherwise a reader that joins the rows sees the particle brake along
the whole step and loses light.

Method.  Each step of a primary starts from the stored velocity. Its light is
computed twice: from the pair of rows, as LightHit does it, and by integrating
``1 - 1/(beta n)^2`` along the true path with the velocity that falls by the
restricted ionisation loss of the literature. The second number does not use
the energy deposit of Geant4 nor the velocity at the end of the step.

Sources.  Heavy particles: Bethe equation with a limit on the energy transfer,
Particle Data Group, Review of Particle Physics 2024 (rev. March 2025),
eq. (34.11), density effect eq. (34.7). Electrons: Berger-Seltzer formula with
the same limit, as in ``G4MollerBhabhaModel::ComputeDEDXPerVolume`` of Geant4
11.4.1; with the limit ``T/2`` and without the density effect it is the PDG
eq. (34.23), which :func:`test_restricted_electron_loss_has_the_pdg_limit`
checks.
"""
import numpy as np
import pytest

from lighthit_g4 import event_count, read_event, read_header

from conftest import simulate

K_MEV_CM2_PER_MOL = 0.307075        # 4 pi N_A r_e^2 m_e c^2, PDG table 34.1
Z_OVER_A_WATER = 10.0 / 18.015      # mol/g
WATER_DENSITY_G_CM3 = 1.0           # G4_WATER, the material of the volume
EXCITATION_WATER_MEV = 75.0e-6      # Sternheimer et al., with the density effect below
# density effect of water, Sternheimer et al., At. Data Nucl. Data Tables 30 (1984) 261,
# as listed in Phys. Rev. D 63 (2001) 094020, table I
DENSITY_C, DENSITY_X0, DENSITY_X1, DENSITY_A, DENSITY_M = 3.502, 0.240, 2.800, 0.091, 3.477
INDEX = 1.35                        # refractive index of the light in this test
ENERGY_GEV = {2212: 1.0, 211: 1.0, 11: 0.1}
EVENTS = 400
# The rows must reproduce the light of the primary tracks to this share. Measured with 400
# tracks each: +3.6e-5 (p), +1e-6 (pi+), -4.6e-5 (e-). With one row per step, the velocity
# after the process, the difference is -2.4e-2, -6.3e-3 and -1.4e-4.
LIGHT_TOLERANCE = 1e-4


def density_effect(beta_gamma):
    x = np.log10(beta_gamma)
    high = 2 * np.log(10) * x - DENSITY_C
    middle = high + DENSITY_A * np.maximum(DENSITY_X1 - x, 0.0) ** DENSITY_M
    return np.where(x > DENSITY_X0, middle, 0.0)


def heavy_loss_MeV_per_m(gamma, mass, electron_mass, limit):
    """PDG eq. (34.11): loss to electrons in transfers below ``limit`` (MeV)."""
    beta2 = 1.0 - 1.0 / gamma ** 2
    beta2_gamma2 = gamma ** 2 - 1.0
    ratio = electron_mass / mass
    largest = 2 * electron_mass * beta2_gamma2 / (1 + 2 * gamma * ratio + ratio ** 2)
    limit = np.minimum(limit, largest)
    logarithm = np.log(2 * electron_mass * beta2_gamma2 * limit / EXCITATION_WATER_MEV ** 2)
    bracket = 0.5 * logarithm - 0.5 * beta2 * (1 + limit / largest) - 0.5 * density_effect(np.sqrt(beta2_gamma2))
    return 100 * WATER_DENSITY_G_CM3 * K_MEV_CM2_PER_MOL * Z_OVER_A_WATER / beta2 * bracket


def electron_bracket(gamma, electron_mass, limit):
    """Berger-Seltzer bracket for electrons, transfers below ``limit`` (MeV), without the density effect."""
    tau = gamma - 1.0
    d = np.minimum(limit / electron_mass, 0.5 * tau)
    beta2 = 1.0 - 1.0 / gamma ** 2
    excitation = EXCITATION_WATER_MEV / electron_mass
    return (np.log(2 * (tau + 2) / excitation ** 2) - 1 - beta2 + np.log((tau - d) * d) + tau / (tau - d)
            + (0.5 * d ** 2 + (2 * tau + 1) * np.log(1 - d / tau)) / gamma ** 2)


def electron_loss_MeV_per_m(gamma, mass, electron_mass, limit):
    beta2 = 1.0 - 1.0 / gamma ** 2
    bracket = electron_bracket(gamma, electron_mass, limit) - density_effect(np.sqrt(gamma ** 2 - 1))
    return 100 * WATER_DENSITY_G_CM3 * 0.5 * K_MEV_CM2_PER_MOL * Z_OVER_A_WATER / beta2 * bracket


def yield_per_m(gamma):
    """Cherenkov yield ``1 - 1/(beta n)^2`` of a unit path, zero below the threshold."""
    beta2 = 1.0 - 1.0 / gamma ** 2
    return np.maximum(1.0 - 1.0 / (INDEX ** 2 * np.maximum(beta2, 1e-300)), 0.0)


NODES, WEIGHTS = np.polynomial.legendre.leggauss(64)
FRACTION = 0.5 * (NODES + 1)
WEIGHT = 0.5 * WEIGHTS


def light_of_rows(gamma_start, gamma_end, length_m):
    """Light of steps with ``gamma`` linear along the path, metres of a track with yield 1."""
    gamma = gamma_start[:, None] + (gamma_end - gamma_start)[:, None] * FRACTION
    return length_m * (yield_per_m(gamma) @ WEIGHT)


def light_of_continuous_loss(gamma_start, length_m, mass, loss):
    """The same with ``d gamma / d s = -loss / mass``, second order in the step."""
    first = gamma_start - loss(gamma_start) * 0.5 * length_m / mass
    middle = np.maximum(first, 1.0 + 1e-6)
    slope = loss(middle) / mass
    gamma = np.maximum(gamma_start[:, None] - (slope * length_m)[:, None] * FRACTION, 1.0 + 1e-9)
    return length_m * (yield_per_m(gamma) @ WEIGHT)


@pytest.fixture(scope="module", params=[2212, 211, 11], ids=["p", "pi+", "e-"])
def primary_steps(request, tmp_path_factory):
    """Rows of the primaries only, with the mass and the cut energies of the run."""
    pdgid = request.param
    path = simulate(tmp_path_factory.mktemp("steps") / "primary.h5", "--pdg", pdgid,
                    "--energy-GeV", ENERGY_GEV[pdgid], "-n", EVENTS, "--secondaries", "none", "--seed", 100)
    header = read_header(path)
    tracks = np.concatenate([read_event(path, i).tracks for i in range(event_count(path))])
    return pdgid, tracks, header


def test_restricted_electron_loss_has_the_pdg_limit():
    """Limit ``T/2``: the bracket of PDG eq. (34.23)."""
    electron_mass = 0.510999
    gamma = np.array([1.5, 3.0, 50.0, 2000.0])
    beta2_gamma2 = gamma ** 2 - 1
    beta2 = beta2_gamma2 / gamma ** 2
    logarithm = np.log(electron_mass * beta2_gamma2 * electron_mass * (gamma - 1) / 2 / EXCITATION_WATER_MEV ** 2)
    pdg = (logarithm + (1 - beta2) - (2 * gamma - 1) / gamma ** 2 * np.log(2)
           + ((gamma - 1) / gamma) ** 2 / 8)
    assert electron_bracket(gamma, electron_mass, np.inf) == pytest.approx(pdg, rel=1e-12)


def test_light_of_the_rows_is_that_of_continuous_loss(primary_steps):
    pdgid, tracks, header = primary_steps
    mass = header["primaries"][str(pdgid)]["mass_MeV"]
    electron_mass = header["electron_mass_MeV"]
    limit = header["production_cut_energy_MeV"]["e-"]
    formula = electron_loss_MeV_per_m if pdgid == 11 else heavy_loss_MeV_per_m
    gamma = 1.0 + tracks["e_kin_GeV"] * 1e3 / mass
    ends = np.flatnonzero(tracks["step_length_m"] > 0)
    starts, length = ends - 1, tracks["step_length_m"][ends]
    radiates = yield_per_m(gamma[starts]) > 0
    starts, ends, length = starts[radiates], ends[radiates], length[radiates]
    rows = light_of_rows(gamma[starts], gamma[ends], length).sum()
    reference = light_of_continuous_loss(gamma[starts], length, mass,
                                         lambda g: formula(g, mass, electron_mass, limit)).sum()
    assert rows == pytest.approx(reference, rel=LIGHT_TOLERANCE)


def test_second_row_is_the_same_vertex_with_less_energy(primary_steps):
    _, tracks, _ = primary_steps
    start = tracks["e_kin_GeV"] == tracks["e_kin_GeV"][0]
    second = np.flatnonzero((tracks["step_length_m"] == 0) & ~start)
    assert len(second) > 0
    for column in ("uid", "x_m", "y_m", "z_m", "t_ns"):
        assert np.array_equal(tracks[column][second], tracks[column][second - 1])
    assert np.all(tracks["step_length_m"][second - 1] > 0)
    assert np.all(tracks["e_kin_GeV"][second] < tracks["e_kin_GeV"][second - 1])
    assert np.all(tracks["beta"][second] <= tracks["beta"][second - 1])


def test_lighthit_light_is_that_of_the_rows(primary_steps):
    """LightHit gets the same light, and nothing from the pairs of equal vertices."""
    sources = pytest.importorskip("lighthit.sources")
    from lighthit.constants import FRANK_TAMM_PREFACTOR_NM_PER_M
    pdgid, tracks, header = primary_steps
    mass = header["primaries"][str(pdgid)]["mass_MeV"]
    start = np.flatnonzero((tracks["step_length_m"] == 0) & (tracks["e_kin_GeV"] == tracks["e_kin_GeV"][0]))
    event = tracks[start[0]:start[1]]
    elements = sources.G4Shower.from_rows(event, reference_phase_index=INDEX).elements
    gamma = 1.0 + event["e_kin_GeV"] * 1e3 / mass
    ends = np.flatnonzero(event["step_length_m"] > 0)
    expected = light_of_rows(gamma[ends - 1], gamma[ends], event["step_length_m"][ends]).sum()
    assert elements.light_at_reference_index().sum() == pytest.approx(FRANK_TAMM_PREFACTOR_NM_PER_M * expected, rel=1e-3)


MAX_STEP_M = 2e-3


@pytest.fixture(scope="module", params=["core", "geant4_pybind"])
def limited_electron(request, tmp_path_factory):
    """Electrons of 0.1 GeV with steps of at most MAX_STEP_M."""
    if request.param == "geant4_pybind":
        pytest.importorskip("geant4_pybind")
    path = tmp_path_factory.mktemp(request.param) / "electron.h5"
    return simulate(path, "--pdg", 11, "--energy-GeV", 0.1, "-n", 3, "--seed", 3, "--backend", request.param,
                    "--max-step-m", MAX_STEP_M)


def test_longest_step(limited_electron):
    assert read_header(limited_electron)["config"]["max_step_m"] == MAX_STEP_M
    longest = [read_event(limited_electron, k).tracks["step_length_m"].max() for k in range(3)]
    # steps of the full length are there, and none is longer
    np.testing.assert_allclose(longest, MAX_STEP_M, rtol=1e-9)
