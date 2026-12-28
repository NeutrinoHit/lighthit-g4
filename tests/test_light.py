"""The light sink against LightHit's reference on the same steps (lighthit.streamed)."""
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

lh = pytest.importorskip("lighthit")
pytest.importorskip("numba")
from lighthit.direct_ring import RingConfig, example_step  # noqa: E402
from lighthit.streamed import StreamPlan, stream_elements  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src"


def child_env():
    """Environment of a Geant4 run in its own process: src/ first, unless
    LIGHTHIT_G4_INSTALLED=1 tests the installed package (a wheel)."""
    env = dict(os.environ)
    if not env.get("LIGHTHIT_G4_INSTALLED"):
        env["PYTHONPATH"] = os.pathsep.join([str(SRC), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return env

KERNEL = '''
import numpy as np
import lighthit as lh

def kernel():
    rng = np.random.default_rng(8)
    strings = rng.uniform(-50, 50, size=(5, 2))
    positions = np.array([[x, y, z] for x, y in strings for z in np.arange(-90., 91., 15.)])
    medium = lh.SpectralMedium([350., 450., 610.], [0.06, 0.03, 0.09], [0.03, 0.02, 0.01],
                               [1.352, 1.341, 1.333], [1.40, 1.37, 1.35], g=0.9)
    detector = lh.DetectorArray(
        positions, np.tile([0., 0., -1.], (len(positions), 1)), 0.15,
        lambda c: 0.3 + 0.7 * np.clip((np.asarray(c) + 1) / 2, 0, 1),
        lambda w: 0.2 + 0.1 * np.sin(np.asarray(w, float) / 40.),
        receiver_surface=lh.SphereSurface(0.216),
        identifiers={"string_id": np.repeat(np.arange(5), len(positions) // 5)})
    return lh.TransportKernel(medium, detector, lh.KernelConfig(
        omega_per_ns=np.array([0.]), acceptance_degree=6, threshold_pe=0.,
        relative_time_edges_ns=np.arange(-20., 300., 5.)))
'''
namespace = {}
exec(KERNEL, namespace)
kernel = namespace["kernel"]


def compare(got, ref, rtol=1e-11):
    for key in ("steps", "ring_steps", "pairs", "tested"):
        np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
    for key in ("light", "ring_light", "charge", "skipped", "earliest_ns", "bins"):
        a, b = np.asarray(got[key]), np.asarray(ref[key])
        np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
        finite = np.isfinite(b)
        scale = np.max(np.abs(b[finite]), initial=0.0)
        np.testing.assert_allclose(a[finite], b[finite], rtol=rtol, atol=rtol * scale, err_msg=key)
    for k in range(len(ref["cell_key"])):
        ka, kb = got["cell_key"][k], ref["cell_key"][k]
        oa, ob = np.lexsort(ka.T[::-1]), np.lexsort(kb.T[::-1])
        np.testing.assert_array_equal(ka[oa], kb[ob])
        sa, sb = got["cell_sums"][k][oa], ref["cell_sums"][k][ob]
        np.testing.assert_allclose(sa[:, :11], sb[:, :11], rtol=1e-12, atol=1e-300)
        # direction moments: the spread inside a step follows 1 - s/t, which carries the
        # rounding of the chord length (1e-16 / (1 - s/t)); compare them to the cell's light
        light = np.abs(sb[:, :1])
        excess = np.abs(sa[:, 11:] - sb[:, 11:]) / (light + 1e-300)
        assert excess.max(initial=0.0) <= 1e-12, excess.max()


def test_sink_equals_lighthit_and_does_not_depend_on_threads_or_blocks():
    from lighthit_g4 import LightSink
    k = kernel()
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([3., -2., 5.], [0.3, 0.2, 0.93], 4.0),
                                         charged_track_length_m=30., elements=3000, seed=2)
    steps = replace(shower.elements, cone_model="spectral")
    component = (np.arange(len(steps.length_m)) % 3 == 0).astype(np.int64)
    plan = StreamPlan.of(k, steps.start_m[0], times_ns=4.0, axis=(0.3, 0.2, 0.93), components=2)
    ref = stream_elements(plan, steps, component)
    results = []
    for threads, block in ((1, None), (3, 700)):
        sink = LightSink(plan, threads=threads, block=block)
        sink.add_steps(steps, component)
        sink.finish()
        results.append(sink.result())
        compare(results[-1], ref)
    np.testing.assert_array_equal(results[0]["charge"], filled_again(plan, steps, component)["charge"])
    assert results[0]["charge"].sum() > 0 and len(results[0]["cell_key"][1]) > 0


def test_taken_cells_equal_the_result_and_leave_the_sink():
    from lighthit_g4 import LightSink
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([3., -2., 5.], [0.3, 0.2, 0.93], 4.0),
                                         charged_track_length_m=30., elements=3000, seed=2)
    steps = replace(shower.elements, cone_model="spectral")
    plan = StreamPlan.of(kernel(), steps.start_m[0], times_ns=4.0, axis=(0.3, 0.2, 0.93), components=2)
    sink = LightSink(plan, threads=2)
    # the second time in the sink that gave its cells away
    for _ in range(2):
        sink.reset()
        sink.add_steps(steps)
        sink.finish()
        result, taken = sink.result(), sink.take_result()
        assert set(result) == set(taken) and len(result["cell_key"][0]) > 0
        for name in result:
            for one, other in zip(result[name], taken[name]):
                np.testing.assert_array_equal(one, other, err_msg=name)
        with pytest.raises(RuntimeError):
            sink.result()
        with pytest.raises(RuntimeError):
            sink.take_result()


def ring_kernel(positions, **identifiers):
    """The water and the wavelengths of :func:`kernel` with other OMs, all with acceptance 1."""
    base = kernel()
    positions = np.asarray(positions, float)
    detector = lh.DetectorArray(positions, np.tile([0., 0., -1.], (len(positions), 1)), 0.15,
                                lambda c: np.ones_like(np.asarray(c, float)),
                                lambda w: np.full_like(np.asarray(w, float), 0.2),
                                receiver_surface=lh.SphereSurface(0.216), identifiers=identifiers)
    return lh.TransportKernel(base.medium, detector, base.config)


def filled(plan, steps):
    """What one sink thread makes of stored steps."""
    from lighthit_g4 import LightSink
    sink = LightSink(plan, threads=1)
    sink.add_steps(steps)
    sink.finish()
    return sink.result()


def test_an_om_between_two_crossings_of_its_string_is_read_once():
    """A narrow cone along x crosses a vertical string 3 m away above and below the axis.

    With beta = 0.7614 the cone angles are 0.172-0.240 rad and the angle of the OM sphere at
    3 m is 0.072 rad: the string is inside the widened band at heights 0.30-0.97 m on either
    side. Widened by the margin of 1 m both ranges hold the OM at 0.4 m.
    """
    k = ring_kernel([[3., 0., 0.4]], string_id=np.zeros(1, int))
    step = example_step(direction=(1., 0., 0.), beta=0.7614)
    plan = StreamPlan.of(k, [0., 0., 0.], axis=(1., 0., 0.))
    got = filled(plan, step)
    assert got["tested"][0] == 1 and got["pairs"][0] == 1
    assert got["charge"].sum() > 0
    compare(got, stream_elements(plan, step))


def test_the_bound_of_a_skipped_pair_is_above_its_charge():
    """What the tolerance removes from an OM is not larger than the sum of the skipped bounds.

    OMs on a circle about the start of one step with a wide spread of its direction, from
    inside the cone to far outside; the tolerances cut the pairs at different angles.
    """
    angle = np.linspace(0.3, 1.3, 201)
    k = ring_kernel(30. * np.c_[np.sin(angle), np.zeros_like(angle), np.cos(angle)])
    skipped_pairs = 0
    for kappa in (400., 1000., 3000.):
        step = example_step(kappa=kappa)
        plans = {tolerance: StreamPlan.of(k, [0., 0., 0.], ring=RingConfig(pair_tolerance_pe=tolerance))
                 for tolerance in (0., 1e-7, 1e-6, 1e-5, 1e-4)}
        full = filled(plans.pop(0.), step)["charge"][0]
        for plan in plans.values():
            got = filled(plan, step)
            lost = full - got["charge"][0]
            skipped_pairs += np.count_nonzero(lost > 0)
            assert np.all(lost <= got["skipped"][0] * (1 + 1e-12) + 1e-18)
    assert skipped_pairs > 100


def test_the_light_of_a_step_beside_an_om_equals_lighthit():
    """Pairs taken ray by ray: sharp, narrow and wide spread, whole and partial band, down to 1 mm from the glass."""
    from lighthit_g4 import LightSink
    radius_m = 0.216
    away = np.array([[0.6, 0.2, 0.77], [0.0, 0.0, 1.0], [-0.5, 0.6, -0.62], [0.3, 0.66, 0.69]])
    positions = np.concatenate([(radius_m + gap) * (away / np.linalg.norm(away, axis=1)[:, None])
                                for gap in (0.001, 0.05, 0.5, 3.0)])
    plan = StreamPlan.of(ring_kernel(positions), np.zeros(3))
    charges = []
    for beta in (1.0, 0.745):
        for kappa in (None, 1e5, 300.0, 5.0):
            steps = example_step(beta=beta, kappa=kappa, length_m=1e-4)
            got, ref = filled(plan, steps), stream_elements(plan, steps)
            compare(got, ref, rtol=1e-10)
            charges.append(np.asarray(ref["charge"]).sum())
    assert min(charges) > 0


def step_rows(beta):
    """Two vertices 2 mm apart, true path 2.1 mm, with the velocities ``beta``."""
    from lighthit_g4.simulation import TRACK_DTYPE
    rows = np.zeros(2, TRACK_DTYPE)
    rows["uid"] = 1
    rows["z_m"] = [0.0, 0.002]
    rows["step_length_m"] = [0.0, 0.0021]
    rows["beta"] = beta
    return rows


@pytest.mark.parametrize("beta", [(0.95, 0.85), (0.80, 0.60), (0.60, 0.80)])
def test_light_of_one_step_equals_lighthit(beta):
    """A step that slows down, one that crosses the threshold downwards and one upwards."""
    from lighthit.sources import G4Shower
    from lighthit_g4 import LightSink
    plan = StreamPlan.of(kernel(), [0., 0., 0.])
    sink = LightSink(plan, threads=1)
    sink.add_rows(step_rows(beta))
    sink.finish()
    got = sink.result()["light"][0]
    n = plan.arrays["reference_phase_index"]
    expected = G4Shower.from_rows(step_rows(beta), reference_phase_index=n).elements.coefficient0.sum()
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)


def filled_again(plan, steps, component):
    from lighthit_g4 import LightSink
    sink = LightSink(plan, threads=2)
    sink.add_steps(steps, component)
    sink.finish()
    return sink.result()


GEANT4 = KERNEL + '''
import sys
from dataclasses import replace
import numpy as np
from lighthit.sources import G4Shower
from lighthit.streamed import StreamPlan, stream_elements
from lighthit_g4 import Config, LightSink, Primary, Simulation, Writer

out = sys.argv[1]
vertex = (2.0, -3.0, 20.0)
direction = (0.3, 0.2, -0.93)
sim = Simulation(Config(center_m=vertex, water_radius_m=200.0, water_height_m=300.0))
plan = StreamPlan.of(kernel(), vertex, axis=direction, components=3)
sink = LightSink(plan, threads=3, block=5000)
primaries = [Primary(211, 3.0, vertex, direction), Primary(15, 50.0, vertex, direction)]
event = sim.run(primaries, seed=4, light=sink, components=[0, 1], decay_components=[None, 2])
with Writer(out, sim) as w:
    w.write(event)
np.savez(out + ".npz", **{k: v for k, v in event.light.items() if not k.startswith("cell_")},
         **{f"cell_key_{k}": v for k, v in enumerate(event.light["cell_key"])},
         **{f"cell_sums_{k}": v for k, v in enumerate(event.light["cell_sums"])})
lean = sim.run(primaries, seed=4, light=sink, components=[0, 1], decay_components=[None, 2],
               tracks=False, particles="primaries")
np.save(out + ".lean.npy", lean.light["charge"])
print(len(event.tracks), len(lean.tracks), len(event.particles), len(lean.particles))
'''


def test_geant4_steps_into_the_sink_equal_lighthit_on_the_written_tracks(tmp_path):
    out = tmp_path / "event.h5"
    env = child_env()
    run = subprocess.run([sys.executable, "-c", GEANT4, str(out)], env=env, capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    rows, lean_rows, listed, lean_listed = map(int, run.stdout.split()[-4:])
    assert lean_rows == 0 and 0 < lean_listed < listed
    from lighthit.sources import G4Shower
    from lighthit_g4 import read_event
    saved = np.load(str(out) + ".npz")
    got = {k: saved[k] for k in saved.files if not k.startswith("cell_")}
    got["cell_key"] = [saved[f"cell_key_{k}"] for k in range(3)]
    got["cell_sums"] = [saved[f"cell_sums_{k}"] for k in range(3)]
    event = read_event(out, 0)
    parts = event.particles
    uid, parent = parts["uid"], parts["parent_uid"]
    group = np.full(len(parts), -1)
    group[uid == 1] = 0
    group[uid == 2] = 1
    group[(parent == 2) & (parts["creator"] == b"Decay")] = 2
    index = np.searchsorted(uid, parent)
    while np.any(group < 0):
        unknown = np.flatnonzero(group < 0)
        group[unknown] = group[index[unknown]]
    steps = replace(G4Shower.from_hdf5(out, 0).elements, cone_model="spectral")
    vertex, direction = (2.0, -3.0, 20.0), (0.3, 0.2, -0.93)
    plan = StreamPlan.of(kernel(), vertex, axis=direction, components=3)
    ref = stream_elements(plan, steps, group[np.searchsorted(uid, steps.uid)])
    compare(got, ref, rtol=1e-10)
    assert np.all(got["steps"] > 0)
    # the same event without keeping steps or the particle table: the same light
    np.testing.assert_array_equal(np.load(str(out) + ".lean.npy"), got["charge"])


MUON = KERNEL + '''
import sys
import numpy as np
from lighthit_g4 import Config, LightSink, Primary, Simulation, Writer
from lighthit.streamed import StreamPlan

out = sys.argv[1]
vertex = (2.0, -3.0, 80.0)
direction = (0.1, -0.05, -0.99)
sim = Simulation(Config(center_m=vertex, water_radius_m=200.0, water_height_m=400.0))
plan = StreamPlan.of(kernel(), vertex, axis=direction, components=2)
sink = LightSink(plan, threads=3, block=4000)
primaries = [Primary(13, 40.0, vertex, direction), Primary(11, 2.0, vertex, direction)]
for shared in (dict(components=[0, 0]), dict(components=[0, 1], decay_components=[None, 0]),
               dict(components=[0, 1], decay_components=[0, None])):
    try:
        sim.run(primaries, seed=7, light=sink, families=[True, False], **shared)
    except ValueError as error:
        assert "component of its own" in str(error), error
    else:
        raise SystemExit(f"a shared family component was accepted: {shared}")
event = sim.run(primaries, seed=7, light=sink, components=[0, 1], families=np.array([True, False]))
with Writer(out, sim) as w:
    w.write(event)
light = event.light
np.savez(out + ".npz", **{k: v for k, v in light.items() if k not in ("cell_key", "cell_sums", "kept_steps")},
         **{f"{name}_{k}": v for name in ("cell_key", "cell_sums", "kept_steps")
            for k, v in enumerate(light[name])})
'''


def test_muon_families_in_the_sink_equal_lighthit_on_the_written_tracks(tmp_path):
    out = tmp_path / "muon.h5"
    env = child_env()
    run = subprocess.run([sys.executable, "-c", MUON, str(out)], env=env, capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    from lighthit.sources import G4Shower
    from lighthit.streamed import (SOFT_FAMILY, particle_ancestry, stream_families, streamed_sources,
                                   StreamedMuon)
    from lighthit_g4 import read_event
    saved = np.load(str(out) + ".npz")
    got = {k: saved[k] for k in saved.files if not k.startswith(("cell_", "kept_"))}
    for name in ("cell_key", "cell_sums", "kept_steps"):
        got[name] = [saved[f"{name}_{k}"] for k in range(2)]
    event = read_event(out, 0)
    steps = replace(G4Shower.from_hdf5(out, 0).elements, cone_model="spectral")
    ancestry = particle_ancestry(event.particles, steps.uid, 1)
    family = stream_families(event.particles, steps.uid, 1)
    component = np.where(ancestry["element_family"] >= 0, 0, 1)
    assert np.all(family[component == 1] == 0) and np.any(family == SOFT_FAMILY)
    vertex, direction = (2.0, -3.0, 80.0), (0.1, -0.05, -0.99)
    plan = StreamPlan.of(kernel(), vertex, axis=direction, components=2)
    ref = stream_elements(plan, steps, component, family)
    compare(got, ref, rtol=1e-10)
    np.testing.assert_allclose(got["kept_steps"][0], ref["kept_steps"][0], rtol=1e-12, atol=1e-12)
    assert len(got["kept_steps"][0]) == np.count_nonzero(steps.uid == 1) and len(got["kept_steps"][1]) == 0
    assert np.all(got["cell_key"][0][:, 7] > 1) and np.all(got["cell_key"][1][:, 7] == 0)
    assert np.any(got["cell_key"][0][:, 7] == SOFT_FAMILY)
    assert np.any((got["cell_key"][0][:, 7] > 1) & (got["cell_key"][0][:, 7] != SOFT_FAMILY))
    muon, shower = streamed_sources(plan, got, muons={0: (event.particles, 1)})
    assert isinstance(muon, StreamedMuon) and not isinstance(shower, StreamedMuon)
    assert np.count_nonzero(muon.elements.uid == 1) == len(got["kept_steps"][0])
    assert set(np.unique(muon.ancestry["element_family"])) <= set(muon.ancestry["uid"]) | {1}
    soft = muon.ancestry["uid"] == SOFT_FAMILY
    assert soft.sum() == 1 and muon.ancestry["energy_GeV"][soft] == 0.0
    np.testing.assert_array_equal(muon.ancestry["start_m"][soft][0], got["kept_steps"][0][0, :3])
