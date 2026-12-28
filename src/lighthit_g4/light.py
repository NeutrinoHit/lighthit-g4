"""The light of the steps without keeping the steps (LightHit's streamed showers).

A :class:`LightSink` is filled while Geant4 runs (``Simulation.run(...,
light=sink)``): per light component and per OM the direct light, the earliest
arrival and the sums of the finest emission cells, as
``lighthit.streamed.stream_elements`` computes them from stored steps. The
plan (OM tables, clock, cell frame) is LightHit's: build it with
``lighthit.streamed.StreamPlan.of(kernel, vertices, ...)`` and turn the result
into sources with ``lighthit.streamed.streamed_showers(plan, event.light)``.

Families (``Simulation.run(..., families=...)``, LightHit's streamed muons):
a primary with its flag set keeps its own steps as they are
(``result["kept_steps"]``), and the cells of its descendants carry the uid of
the daughter of the primary they descend from (last column of
``result["cell_key"]``). Daughters that are e+- or gamma of total energy
below the plan's ``soft_family_GeV``, made neither in a nuclear process nor
in a decay, share ``SOFT_FAMILY`` (2**62); everything else has family 0.
``lighthit.streamed.streamed_sources(plan, result, muons=...)`` turns such a
component into a muon source. A flagged primary needs a light component of
its own.
"""
import numpy as np

__all__ = ["LightSink", "PARTICLES"]

#: what ``Simulation.run(particles=...)`` keeps of the particle table
PARTICLES = {"all": 0, "primaries": 1, "none": 2}


class LightSink:
    """C++ light sink for one plan; ``threads`` workers (default: all cores)."""

    def __init__(self, plan, *, threads=None, block=None):
        from . import _core
        arrays = getattr(plan, "arrays", plan)
        self._sink = _core.LightSink(dict(arrays), int(threads or 0), int(block or 0))
        self.plan = plan

    @property
    def components(self):
        return self._sink.components

    @property
    def threads(self):
        return self._sink.threads

    def reset(self):
        self._sink.reset()

    def finish(self):
        self._sink.finish()

    def add_steps(self, elements, component=None, family=None):
        """Stored steps (``lighthit.SpectralLightElements``, threshold already applied);
        ``family`` per step (default 0, -1 kept as a step). Their ``direction_kappa``
        (default inf, sharp steps) sets the spread of their direction."""
        n = len(elements.length_m)
        kappa = getattr(elements, "direction_kappa", None)
        kappa = np.full(n, np.inf) if kappa is None else np.asarray(kappa, float)
        component = np.zeros(n, np.int64) if component is None else np.asarray(component, np.int64)
        family = np.zeros(n, np.int64) if family is None else np.asarray(family, np.int64)
        c = np.ascontiguousarray
        self._sink.add_steps(c(elements.start_m, float), c(elements.direction, float),
                             c(elements.length_m, float), c(elements.coefficient0, float),
                             c(elements.coefficient2, float), c(elements.beta, float),
                             c(elements.start_ns, float), c(elements.end_ns, float), c(component),
                             c(family), c(kappa))

    def add_rows(self, tracks, component=None, family=None):
        """Stored vertices in the track format (rows of one ``uid`` contiguous)."""
        n = len(tracks)
        component = np.zeros(n, np.int64) if component is None else np.asarray(component, np.int64)
        family = np.zeros(n, np.int64) if family is None else np.asarray(family, np.int64)
        c = np.ascontiguousarray
        self._sink.add_points(c(tracks["uid"], np.int64), c(component), c(family),
                              c(tracks["x_m"], float),
                              c(tracks["y_m"], float), c(tracks["z_m"], float),
                              c(tracks["t_ns"], float), c(tracks["beta"], float),
                              c(tracks["step_length_m"], float))

    def result(self):
        """Dictionary of arrays (the layout of ``lighthit.streamed.stream_elements``)."""
        return self._sink.result()

    def take_result(self):
        """:meth:`result` with the cells moved out of the sink instead of copied.

        The 60 million cells of a shower of 200 TeV take 12 GB. The sink has no result
        afterwards (:meth:`result` raises) until :meth:`reset` or the next
        ``Simulation.run``, which uses this method for ``Event.light``."""
        return self._sink.take_result()
