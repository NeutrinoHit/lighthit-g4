"""Primaries that Geant4 cannot simulate are refused; what leaves the water is counted."""
import json
import math
import os
import subprocess
import sys

import pytest

from lighthit_g4 import kinetic_limit_GeV

from conftest import SRC

SCRIPT = """
import json, sys
import numpy as np
from lighthit_g4 import Config, Primary, Simulation
backend = sys.argv[1]
sim = Simulation(Config(backend=backend, water_radius_m=10.0, water_height_m=20.0, center_m=(0.0, 5.0, 0.0)))
out = {"limits": sim.energy_limits_GeV}

def refused(primary, run=sim.run):
    try:
        run(primary)
    except (ValueError, RuntimeError) as error:
        return [type(error).__name__, str(error)]
    return None

inside = (0.0, 5.0, 0.0)
out["pion"] = refused(Primary(211, 1.5e5, inside))
out["gamma"] = refused(Primary(22, 1.5e5, inside))
out["alpha"] = refused(Primary(1000020040, 4.5e5, inside))
out["muon"] = refused(Primary(13, 2e7, inside))
out["side"] = refused(Primary(13, 1.0, (0.0, -5.1, 0.0)))
out["top"] = refused(Primary(13, 1.0, (0.0, 5.0, 10.1)))
if backend == "core":
    # past the check, as a secondary above the limit would get there
    engine = lambda primary: sim.engine.run((primary,), 1)
    out["interaction"] = refused(Primary(211, 1.5e5, (0.0, 5.0, -10.0)), engine)
event = sim.run(Primary(13, 20.0, (0.0, 5.0, 8.0)), seed=5)
out["info"] = event.info
out["last_muon_energy_GeV"] = float(event.tracks["e_kin_GeV"][event.tracks["uid"] == 1][-1])
print(json.dumps(out))
"""


@pytest.fixture(scope="module", params=["core", "geant4_pybind"])
def guarded(request):
    if request.param == "geant4_pybind":
        pytest.importorskip("geant4_pybind")
    env = dict(os.environ)
    if not env.get("LIGHTHIT_G4_INSTALLED"):
        env["PYTHONPATH"] = os.pathsep.join([str(SRC), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    result = subprocess.run([sys.executable, "-c", SCRIPT, request.param], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return json.loads(result.stdout.splitlines()[-1])


def test_limits_are_those_of_geant4(guarded):
    # 100 TeV: G4HadronicParameters of Geant4 11.4.1; the electromagnetic one is set by Config
    assert guarded["limits"] == {"hadronic": pytest.approx(1e5), "electromagnetic": pytest.approx(1e7)}


@pytest.mark.parametrize("name", ["pion", "gamma", "alpha", "muon"])
def test_primary_above_the_models_is_refused(guarded, name):
    kind, text = guarded[name]
    assert kind == "ValueError" and "no models" in text


@pytest.mark.parametrize("name", ["side", "top"])
def test_primary_outside_the_water_is_refused(guarded, name):
    kind, text = guarded[name]
    assert kind == "ValueError" and "outside the water" in text


def test_interaction_above_the_models_is_an_exception(guarded):
    if "interaction" not in guarded:
        pytest.skip("C++ backend only")
    kind, text = guarded["interaction"]
    assert kind == "RuntimeError" and "pi+" in text


def test_energy_that_left_is_counted(guarded):
    """A 20 GeV muon 2 m below the upper face leaves with the energy of its last row."""
    info = guarded["info"]
    assert info["left_volume_particles"] >= 1
    assert guarded["last_muon_energy_GeV"] <= info["left_volume_energy_GeV"] <= 20.0
    assert info["left_volume_energy_GeV"] > 19.0


def test_kinetic_limits():
    limits = {"hadronic": 1e5, "electromagnetic": 1e7}
    nucleus = {"type": "nucleus", "baryon_number": 16, "charge": 8.0}
    assert kinetic_limit_GeV(nucleus, limits) == 1.6e6
    assert kinetic_limit_GeV({"type": "gamma", "baryon_number": 0, "charge": 0.0}, limits) == 1e5
    assert kinetic_limit_GeV({"type": "lepton", "baryon_number": 0, "charge": 1.0}, limits) == 1e7
    assert kinetic_limit_GeV({"type": "lepton", "baryon_number": 0, "charge": 0.0}, limits) == math.inf
