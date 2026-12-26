"""Decay products of muons that stop in water: free, from the atomic orbit, and capture."""
import collections

import numpy as np
import pytest

from lighthit_g4 import event_count, read_event, read_header
from lighthit_g4.decays import decay_products, decay_vertex

from conftest import simulate

EVENTS = 60
ENERGY_GEV = 0.1        # stops within half a metre of water


def stopped_muons(tmp_path_factory, pdgid):
    path = simulate(tmp_path_factory.mktemp("muon") / "muon.h5", "--pdg", pdgid, "--energy-GeV", ENERGY_GEV,
                    "-n", EVENTS, "--seed", 4)
    assert event_count(path) == EVENTS
    return path, [read_event(path, i) for i in range(EVENTS)]


@pytest.fixture(scope="module")
def negative(tmp_path_factory):
    return stopped_muons(tmp_path_factory, 13)


@pytest.fixture(scope="module")
def positive(tmp_path_factory):
    return stopped_muons(tmp_path_factory, -13)


def test_a_positive_muon_decays_freely(positive):
    for event in positive[1]:
        assert sorted(decay_products(event)["pdgid"]) == [-14, -11, 12]


def test_a_stopped_negative_muon_decays_from_the_orbit_or_is_captured(negative):
    """The decay gives e-, anti-nu_e, nu_mu; the capture nu_mu without anti-nu_e and no decay products."""
    outcomes = collections.Counter()
    for event in negative[1]:
        products = decay_products(event)
        daughters = event.daughters(1)
        at_rest = daughters[daughters["creator"] == b"muMinusCaptureAtRest"]
        assert 14 in at_rest["pdgid"]
        if len(products):
            assert sorted(products["pdgid"]) == [-12, 11, 14]
            position_m, time_ns = decay_vertex(event)
            assert np.linalg.norm(position_m) < 1.0 and time_ns > 0
        else:
            assert -12 not in at_rest["pdgid"] and decay_vertex(event) is None
        outcomes[bool(len(products))] += 1
    # Geant4 11.4.1 in water: 254 decays among 300 stopped mu-
    assert outcomes[True] > outcomes[False] > 0


def test_the_decay_from_the_orbit_conserves_energy(negative):
    """The products carry the muon mass less the binding energy in oxygen, 0.17 MeV."""
    mass_MeV = read_header(negative[0])["primaries"]["13"]["mass_MeV"]
    for event in negative[1]:
        products = decay_products(event)
        if len(products):
            total_MeV = 1e3 * (products["e_kin_GeV"] + products["mass_GeV"]).sum()
            assert 0 <= mass_MeV - total_MeV < 0.3
