"""One Geant4 application: a water cylinder, a particle gun, recorded steps.

An event starts from one primary or from a list of primaries (for example the
final state of a neutrino interaction from an event generator): each primary
is its own vertex with its own start, time and polarization, and Geant4
numbers them ``uid = 1, 2, ...`` in the order of the list (``parent_uid = 0``).

Two backends run the same application with the same rules: the C++ core
(``backend="core"``, Geant4 linked into ``lighthit_g4._core``) and the
geant4_pybind version with the user actions in Python
(``backend="geant4_pybind"``), kept as a reference.

The world is a cylinder of NIST water (``G4_WATER``) with a vertical axis.
Every charged step is recorded as two vertices of its particle: the start of
the first step (``step_length_m = 0``) and the end of every step.  This is the
row layout that LightHit reads (``lighthit.sources.G4Shower.from_hdf5``):
consecutive rows of one ``uid`` form a step, and the stored true path length
belongs to the row that ends the step.

A step ends where a process acts: a collision, a bremsstrahlung photon, a
delta electron. Along the step the particle loses energy only by the deposit
``dE``; the rest goes at the last point. So the row that ends the step holds
the velocity and the kinetic energy ``T0 - dE`` before that process, and if
the process took energy, a second row at the same vertex with
``step_length_m = 0`` holds the values after it, where the next step starts.
A reader that integrates the light between consecutive rows gets the light of
the continuous slowing down, and nothing from the pair of equal vertices.
Without the second row a proton of 1 GeV would seem to brake along the whole
step before its collision (its light would be 1.2 % too small).

Every new track is listed in the particle table with its parent, creator
process and start, also when it is killed at once (neutrinos, or all
secondaries with ``secondaries="none"``), so that the history of any
particle (production, decay vertex, decay products, neutrinos) can be read back.  The
only tracks left out are the electrons and gammas killed below the light
threshold (see below): they are counted in ``Event.info``.

``Event.info`` also holds the number of particles that left the water,
charged and neutral, and the sum of their kinetic energies
(``left_volume_particles``, ``left_volume_energy_GeV``): their light outside
is not in the event. Neutrinos are not tracked and not in this sum.

Energy limits.  The hadronic models of Geant4 end at
``G4HadronicParameters::GetMaxEnergy``, 100 TeV per nucleon; above it Geant4
finds no model at the first interaction and stops the program. The
electromagnetic tables end at ``G4EmParameters::MaxKinEnergy``, 100 TeV in
Geant4 and ``Config.em_max_energy_GeV`` here: above their last energy the pair
production of a muon would not grow any more. :meth:`Simulation.run` refuses a
primary above its limit (:func:`kinetic_limit_GeV`). A secondary hadron or
gamma above the hadronic limit that interacts aborts its event, and ``run``
raises ``RuntimeError`` (C++ backend; with geant4_pybind the program stops).
The photonuclear cross section of the muon is constant above 1 PeV
(``G4KokoulinMuonNuclearXS``).

Step length.  Geant4 chooses the steps: between two collisions an electron
scatters many times and turns inside one step. ``Config.max_step_m`` limits the
step of every charged particle, which resolves this at the price of many more
rows; it is the reference for the light of the default steps.

Light thresholds.  A particle radiates Cherenkov light only while
``beta * n > 1``.  With ``cherenkov_index = n`` the kinetic threshold of a
particle of mass ``M`` is ``T = M (1 / sqrt(1 - 1/n^2) - 1)``.  The run kills

* an electron (new or slowing down) below the electron threshold ``T_e``:
  its own light is zero and every photon or delta electron it can still make
  carries less than its kinetic energy, so it is below ``T_e`` too;
* a gamma with energy below ``T_e``: the Compton or photoelectron it can make
  has a kinetic energy below the gamma energy.

Nothing else is killed.  Positrons are kept to the end: the annihilation
gammas can still make visible Compton electrons.  Protons, nuclei and other
hadrons below their own threshold are kept as well: they do not radiate, but
their nuclear interactions can still make visible gammas and pions.
``cherenkov_index`` must not be smaller than the largest
phase index used downstream; the default equals the LightHit default
``reference_phase_index``.

Tau decays.  ``tau_decayer="geant4"`` uses the Geant4 decay table (phase
space for the hadronic channels, no polarization); ``tau_decayer="pythia"``
hands tau decays to Pythia 8 (``lighthit_g4.pythia``) with the longitudinal
polarization of the tau (``Primary.polarization`` for a primary tau).
"""
from dataclasses import asdict, dataclass, field
import math

import numpy as np

from ._version import VERSION

__all__ = ["Config", "Primary", "Event", "Simulation", "TRACK_DTYPE",
           "PARTICLE_DTYPE", "kinetic_limit_GeV", "kinetic_threshold_MeV"]

NEUTRINOS = {12, 14, 16}

TRACK_DTYPE = np.dtype([
    ("uid", "<i8"), ("parent_uid", "<i8"), ("pdgid", "<i8"),
    ("x_m", "<f8"), ("y_m", "<f8"), ("z_m", "<f8"), ("t_ns", "<f8"),
    ("beta", "<f8"), ("step_length_m", "<f8"), ("e_kin_GeV", "<f8"),
])

PARTICLE_DTYPE = np.dtype([
    ("uid", "<i8"), ("parent_uid", "<i8"), ("pdgid", "<i8"), ("mass_GeV", "<f8"),
    ("creator", "S24"),
    ("x_m", "<f8"), ("y_m", "<f8"), ("z_m", "<f8"), ("t_ns", "<f8"),
    ("dx", "<f8"), ("dy", "<f8"), ("dz", "<f8"),
    ("e_kin_GeV", "<f8"), ("tracked", "?"),
])


#: Smallest share of the kinetic energy of a step that counts as taken by the
#: process at its end; the rounding of ``T0 - dE`` is far below it. The same
#: number is in ``cpp/core.cpp``.
DISCRETE_LOSS_SHARE = 1e-9


def beta_of_kinetic(kinetic, mass):
    """Velocity ``v/c`` of a particle of kinetic energy ``kinetic`` and mass ``mass`` (one unit)."""
    return math.sqrt(kinetic * (kinetic + 2.0 * mass)) / (kinetic + mass)


def kinetic_limit_GeV(properties, limits):
    """Largest kinetic energy at which Geant4 has models for a particle.

    Parameters
    ----------
    properties : dict
        ``type``, ``baryon_number`` and ``charge`` (``Simulation.particle_properties``).
    limits : dict
        ``hadronic`` (GeV per nucleon) and ``electromagnetic`` (GeV) limits.

    Returns
    -------
    float
        GeV; ``inf`` for a neutral lepton.

    Examples
    --------
    >>> limits = {"hadronic": 1e5, "electromagnetic": 1e7}
    >>> kinetic_limit_GeV({"type": "meson", "baryon_number": 0, "charge": 1.0}, limits)
    100000.0
    >>> kinetic_limit_GeV({"type": "nucleus", "baryon_number": 4, "charge": 2.0}, limits)
    400000.0
    >>> kinetic_limit_GeV({"type": "lepton", "baryon_number": 0, "charge": -1.0}, limits)
    10000000.0
    """
    if properties["type"] != "lepton":
        return min(limits["hadronic"] * max(abs(properties["baryon_number"]), 1), limits["electromagnetic"])
    return limits["electromagnetic"] if properties["charge"] else math.inf


def kinetic_threshold_MeV(mass_MeV, index):
    """Kinetic energy at which ``beta * index = 1``."""
    if index <= 1:
        raise ValueError("the Cherenkov index must exceed 1")
    return mass_MeV * (1.0 / math.sqrt(1.0 - 1.0 / index ** 2) - 1.0)


#: What ``G4EmParameters::SetMaxEnergy`` accepts (Geant4 11.4.1): 600 MeV to 1e7 TeV.
EM_MAX_ENERGY_RANGE_GEV = (0.6, 1e10)


@dataclass(frozen=True)
class Config:
    """Fixed for the whole process: Geant4 allows one run manager."""
    physics_list: str = "FTFP_BERT"
    water_radius_m: float = 1000.0
    water_height_m: float = 1500.0
    center_m: tuple = (0.0, 0.0, 0.0)   # user coordinates of the cylinder centre
    production_cut_m: float = 0.5e-3    # range cut for gamma, e-, e+, proton
    cherenkov_index: float = 1.35
    em_max_energy_GeV: float = 1e7      # end of the electromagnetic tables of Geant4
    max_step_m: float | None = None     # longest step of a charged particle; None: as Geant4 chooses
    kill_below_threshold: bool = True
    secondaries: str = "all"            # "all" or "none" (listed, not tracked)
    tau_decayer: str = "geant4"         # "geant4" (decay table) or "pythia"
    backend: str = "core"               # "core" (C++) or "geant4_pybind"
    seed: int = 1

    def __post_init__(self):
        if self.secondaries not in ("all", "none"):
            raise ValueError("secondaries must be 'all' or 'none'")
        if self.tau_decayer not in ("geant4", "pythia"):
            raise ValueError("tau_decayer must be 'geant4' or 'pythia'")
        if self.backend not in ("core", "geant4_pybind"):
            raise ValueError("backend must be 'core' or 'geant4_pybind'")
        if self.backend == "geant4_pybind" and self.tau_decayer != "geant4":
            raise ValueError("the geant4_pybind backend has only the Geant4 decay tables")
        if len(tuple(self.center_m)) != 3:
            raise ValueError("center_m must have three components")
        for name in ("water_radius_m", "water_height_m", "production_cut_m"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if self.max_step_m is not None and not self.max_step_m > 0:
            raise ValueError("max_step_m must be positive or None")
        if not EM_MAX_ENERGY_RANGE_GEV[0] < self.em_max_energy_GeV < EM_MAX_ENERGY_RANGE_GEV[1]:
            raise ValueError("em_max_energy_GeV must lie between {:g} and {:g} GeV".format(*EM_MAX_ENERGY_RANGE_GEV))
        kinetic_threshold_MeV(1.0, self.cherenkov_index)


@dataclass(frozen=True)
class Primary:
    """One particle: PDG code, kinetic energy, start and direction (user frame).

    ``polarization`` is the longitudinal polarization (helicity), from -1 to 1;
    only external decays use it (``tau_decayer="pythia"``).
    """
    pdgid: int
    energy_GeV: float
    position_m: tuple = (0.0, 0.0, 0.0)
    direction: tuple = (0.0, 0.0, 1.0)
    time_ns: float = 0.0
    polarization: float = 0.0

    def __post_init__(self):
        direction = np.asarray(self.direction, float)
        norm = np.linalg.norm(direction)
        if direction.shape != (3,) or not norm > 0:
            raise ValueError("direction must be a nonzero 3-vector")
        object.__setattr__(self, "direction", tuple(direction / norm))
        object.__setattr__(self, "position_m", tuple(float(v) for v in self.position_m))
        if not self.energy_GeV > 0:
            raise ValueError("energy_GeV must be positive")
        if not -1.0 <= self.polarization <= 1.0:
            raise ValueError("polarization must lie in [-1, 1]")


def as_primaries(primaries):
    """A :class:`Primary` or an iterable of them, as a non-empty tuple."""
    if isinstance(primaries, Primary):
        return (primaries,)
    out = tuple(primaries)
    if not out:
        raise ValueError("an event needs at least one primary")
    for primary in out:
        if not isinstance(primary, Primary):
            raise TypeError(f"expected Primary, got {type(primary).__name__}")
    return out


@dataclass
class Event:
    """One event: ``primaries[k]`` has ``uid = k + 1``."""
    index: int
    primaries: tuple
    seed: int
    tracks: np.ndarray
    particles: np.ndarray
    cpu_s: float = 0.0
    info: dict = field(default_factory=dict)
    light: dict | None = None     # the light sink's result (``Simulation.run(light=...)``)

    @property
    def primary(self):
        """The primary of a one-particle event."""
        if len(self.primaries) != 1:
            raise ValueError(f"the event has {len(self.primaries)} primaries; use Event.primaries")
        return self.primaries[0]

    def particle(self, uid):
        row = self.particles[self.particles["uid"] == uid]
        if len(row) != 1:
            raise KeyError(uid)
        return row[0]

    def daughters(self, uid):
        return self.particles[self.particles["parent_uid"] == uid]


class _CoreEngine:
    """The C++ engine with the interface of the geant4_pybind one."""

    def __init__(self, config, verbose=0):
        from . import _core
        from .datasets import ensure_datasets
        ensure_datasets(verbose=verbose)
        settings = _core.Settings()
        settings.physics_list = config.physics_list
        settings.water_radius_m = config.water_radius_m
        settings.water_height_m = config.water_height_m
        settings.center_m = tuple(float(v) for v in config.center_m)
        settings.production_cut_m = config.production_cut_m
        settings.cherenkov_index = config.cherenkov_index
        settings.em_max_energy_GeV = config.em_max_energy_GeV
        settings.max_step_m = config.max_step_m or 0.0
        settings.kill_below_threshold = config.kill_below_threshold
        settings.track_secondaries = config.secondaries == "all"
        settings.verbose = int(verbose)
        self.decayer = None
        external = []
        if config.tau_decayer == "pythia":
            from .pythia import PythiaDecays
            self.decayer = PythiaDecays(verbose=verbose)
            external = [15, -15]
        self.engine = _core.Engine(settings, self.decayer, external)
        if self.decayer is not None:
            self.decayer.leave_to_geant4(self.engine.tracked_species())
        self.geant4_version = _core.geant4_version
        self.electron_mass_MeV = self.engine.electron_mass_MeV
        self.threshold_e_MeV = self.engine.threshold_e_MeV
        self._core = _core

    def run(self, primaries, seed, light=None, components=None, decay_components=None,
            tracks=True, particles=0, families=None):
        shots = []
        for primary in primaries:
            shot = self._core.Shot()
            shot.pdgid = int(primary.pdgid)
            shot.energy_GeV = float(primary.energy_GeV)
            shot.position_m = primary.position_m
            shot.direction = primary.direction
            shot.time_ns = float(primary.time_ns)
            shot.polarization = float(primary.polarization)
            shots.append(shot)
        rows, listed, info, cpu = self.engine.run(
            shots, int(seed), None if light is None else light._sink,
            list(components or []), list(decay_components or []), bool(tracks), int(particles),
            [int(bool(f)) for f in ([] if families is None else families)])
        return (np.frombuffer(rows, TRACK_DTYPE).copy(),
                np.frombuffer(listed, PARTICLE_DTYPE).copy(), info, cpu)

    def energy_cuts_MeV(self):
        return self.engine.energy_cuts_MeV()

    def energy_limits_GeV(self):
        return self.engine.energy_limits_GeV()

    def particle_properties(self, pdgid):
        return self.engine.particle_properties(int(pdgid))

    def decayer_counts(self):
        counts = self.engine.decayer_counts()
        if self.decayer is not None:
            counts["decayer"] = self.decayer.description
        return counts


class Simulation:
    """Geant4 set up once; :meth:`run` simulates one event from one or more primaries."""
    _instance = None

    def __init__(self, config=Config(), *, verbose=0):
        if Simulation._instance is not None:
            raise RuntimeError("Geant4 allows one Simulation per process")
        Simulation._instance = self
        self.config = config
        if config.backend == "core":
            self.engine = _CoreEngine(config, verbose)
        else:
            from ._g4py import PybindEngine
            self.engine = PybindEngine(config, verbose)
        self.electron_mass_MeV = self.engine.electron_mass_MeV
        self.threshold_e_MeV = self.engine.threshold_e_MeV
        self.events_done = 0
        self.primary_species = set()
        self.energy_limits_GeV = self.engine.energy_limits_GeV()
        self.energy_cuts_MeV = None      # the cuts table is built by the first event

    def particle_properties(self, pdgid):
        """Geant4 definition of one particle: mass, charge, lifetime, decay table
        and who decays it (``"Geant4"`` or ``"external"``)."""
        return self.engine.particle_properties(pdgid)

    def check_primary(self, primary):
        """Raise ``ValueError`` for a primary outside the water or above the models of Geant4."""
        x, y, z = np.asarray(primary.position_m) - np.asarray(self.config.center_m, float)
        if math.hypot(x, y) > self.config.water_radius_m or abs(z) > 0.5 * self.config.water_height_m:
            raise ValueError(f"the primary at {primary.position_m} m is outside the water: radius "
                             f"{self.config.water_radius_m:g} m, height {self.config.water_height_m:g} m, "
                             f"centre {tuple(self.config.center_m)} m")
        limit = kinetic_limit_GeV(self.particle_properties(int(primary.pdgid)), self.energy_limits_GeV)
        if primary.energy_GeV > limit:
            raise ValueError(f"Geant4 has no models for PDG {primary.pdgid} above {limit:g} GeV "
                             f"({primary.energy_GeV:g} GeV asked)")

    def header(self):
        return {
            "package": "lighthit-g4", "version": VERSION,
            "geant4": self.engine.geant4_version.strip("$").replace("Name:", "").strip(),
            "config": {k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in asdict(self.config).items()},
            "electron_mass_MeV": self.electron_mass_MeV,
            "cherenkov_threshold_e_kinetic_MeV": self.threshold_e_MeV,
            "production_cut_energy_MeV": self.energy_cuts_MeV,
            # every primary species shot in this run, as Geant4 defines it
            "primaries": {str(p): self.particle_properties(p) for p in sorted(self.primary_species)},
            "external_decays": self.engine.decayer_counts(),
            "track_columns": list(TRACK_DTYPE.names),
            "particle_columns": list(PARTICLE_DTYPE.names),
            "units": "m, ns, GeV; positions in the user frame (center_m is the water centre)",
        }

    def run(self, primaries, *, seed=None, light=None, components=None, decay_components=None,
            tracks=True, particles="all", families=None):
        """Simulate one event from a :class:`Primary` or a list of them (all
        shot into the same event, ``uid`` 1, 2, ... in list order); the seed
        defaults to ``config.seed + event index``.

        ``light`` (a :class:`lighthit_g4.LightSink`, C++ backend only) receives
        every charged step; ``Event.light`` is then its result. Light
        components: ``components[k]`` of primary ``k`` (default 0),
        ``decay_components[k]`` of its decay products (None: as the primary);
        every other particle has its parent's. ``tracks=False`` keeps no
        steps, ``particles`` keeps ``"all"`` particles, the ``"primaries"`` and
        their daughters, or ``"none"``. ``families[k]`` true (a muon for
        ``lighthit.streamed.streamed_sources(..., muons=...)``): the sink keeps
        the steps of primary ``k`` as they are and labels the cells of its
        descendants by the daughter of ``k`` they descend from (soft e+-,
        gamma daughters share ``SOFT_FAMILY``); such a primary needs a light
        component that no other primary and no ``decay_components`` entry
        uses.
        """
        from .light import PARTICLES
        primaries = as_primaries(primaries)
        if particles not in PARTICLES:
            raise ValueError(f"particles must be one of {sorted(PARTICLES)}")
        options = {}
        families = None if families is None else [bool(f) for f in families]
        if families is not None and (light is None or len(families) != len(primaries)):
            raise ValueError("families need a light sink and one flag per primary")
        if light is not None or not tracks or particles != "all" or components or decay_components:
            if self.config.backend != "core":
                raise ValueError("light sinks and reduced records need backend='core'")
            options = dict(light=light, components=components,
                           decay_components=[-1 if c is None else int(c)
                                             for c in (decay_components or [])],
                           tracks=tracks, particles=PARTICLES[particles], families=families)
        index = self.events_done
        seed = self.config.seed + index if seed is None else int(seed)
        for primary in primaries:
            self.check_primary(primary)
        tracks, particles, info, cpu = self.engine.run(primaries, seed, **options)
        if self.energy_cuts_MeV is None:
            self.energy_cuts_MeV = self.engine.energy_cuts_MeV()
        self.events_done += 1
        self.primary_species.update(int(p.pdgid) for p in primaries)
        return Event(index, primaries, seed, tracks, particles, cpu, info,
                     None if light is None else light.take_result())
