"""Decays found in recorded events."""
import numpy as np

__all__ = ["decay_products", "decay_vertex", "tau_decay_mode"]

#: PDG numbers of the products of a muon decaying from an atomic orbit: e-, anti-nu_e, nu_mu.
ANTI_NU_E = -12
BOUND_MUON_DECAY = (11, ANTI_NU_E, 14)


def decay_products(event, uid=1):
    """Particle rows made in the decay of particle ``uid``
    (empty when it did not decay in the event).

    A stopped negative muon is bound to an atom, and Geant4 lets one process,
    ``muMinusCaptureAtRest``, choose between the decay from the orbit
    (e-, anti-nu_e, nu_mu) and the capture by the nucleus (nu_mu and what the
    nucleus emits). The products of the decay are returned, those of the
    capture are not: only the decay makes an anti-nu_e.
    """
    daughters = event.daughters(uid)
    decayed = daughters[daughters["creator"] == b"Decay"]
    if len(decayed):
        return decayed
    at_rest = daughters[daughters["creator"] == b"muMinusCaptureAtRest"]
    if ANTI_NU_E not in at_rest["pdgid"]:
        return at_rest[:0]
    return at_rest[np.isin(at_rest["pdgid"], BOUND_MUON_DECAY)]


def decay_vertex(event, uid=1):
    """Position (m) and time (ns) of the decay of particle ``uid``, or None."""
    decayed = decay_products(event, uid)
    if not len(decayed):
        return None
    row = decayed[0]
    return np.array([row["x_m"], row["y_m"], row["z_m"]]), float(row["t_ns"])


def tau_decay_mode(event, uid=1):
    """Example classifier for a tau: ``"e"``, ``"mu"`` or ``"hadrons"``, or None
    when the tau did not decay in the event."""
    decayed = decay_products(event, uid)
    if not len(decayed):
        return None
    charged = {int(abs(p)) for p in decayed["pdgid"] if abs(p) not in (12, 14, 16, 22)}
    if charged == {11}:
        return "e"
    if charged == {13}:
        return "mu"
    return "hadrons"
