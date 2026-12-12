"""Fixed population normalization for whole updates or individual backwards."""

from dataclasses import dataclass
import math

from ..data.input_validation import require
from .training_weights import FAMILIES


@dataclass(frozen=True)
class SampledCutoffs:
    hourly: int
    event: int

    def for_family(self, family):
        require(family in FAMILIES, "Unknown forecast family")
        return self.hourly if family == "hourly_joint" else self.event

    def validate(self, inventory, identities):
        seen = {family: set() for family in FAMILIES}
        for identity in identities:
            require(identity.family in seen and identity.split in ("train", "context"),
                    "Training objectives accept only training snapshots or empty context diagnostics")
            if identity.split == "train":
                cutoff = identity.cutoff_minute
                require(cutoff in inventory.cutoffs[identity.family] and cutoff not in seen[identity.family],
                        "Unexpected or duplicate sampled training cutoff")
                seen[identity.family].add(cutoff)
        for family in FAMILIES:
            count = self.for_family(family)
            require(type(count) is int and len(seen[family]) <= count <= len(inventory.cutoffs[family]),
                    f"Invalid actual sampled cutoff count for {family}")


def update_scale(population, sampled, denominator):
    """Coefficient shared by all micrographs from the same update stratum."""
    require(type(population) is int and type(sampled) is int and 0 <= sampled <= population
            and math.isfinite(denominator) and denominator >= 0, "Invalid global normalization population")
    return population / (sampled * denominator) if sampled and denominator else 0.
