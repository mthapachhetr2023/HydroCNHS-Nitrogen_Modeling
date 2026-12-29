"""Create six-item agent input tuples with one six-neighbor graph per seed.

From abm_testing:
    python -m revision_experiments.prepare_network_inputs
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle

from .config import SEEDS
from .networks import random_six_regular_neighbors


ABM_ROOT = Path(__file__).resolve().parents[1]
BASE_ATTR = ABM_ROOT / "exp7_abm" / "abm_agt_attr.pkl"
NETWORK_DIR = ABM_ROOT / "exp7_abm" / "network6"
FIELD_NAMES = ("n_adj", "n_sb", "n_sb_ordered", "cropland", "beta_ab", "id2sb")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def field_hash(value):
    return hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()


def input_path(seed):
    return NETWORK_DIR / f"abm_agt_attr_seed_{seed}.pkl"


def validate_network_tuple(candidate, reference):
    if not isinstance(candidate, tuple) or len(candidate) != 6:
        raise ValueError("Network input must be the original six-item tuple schema")
    if len(reference[3]) != 330:
        raise ValueError("Expected the full 330-agent study population")
    for index in range(1, 6):
        if field_hash(candidate[index]) != field_hash(reference[index]):
            raise ValueError(f"Non-neighbor field changed: {FIELD_NAMES[index]}")
    neighbors, cropland = candidate[0], candidate[3]
    if set(neighbors) != set(cropland):
        raise ValueError("Network keys differ from the 330 farmer IDs")
    for agent_id, adjacent in neighbors.items():
        if len(adjacent) != 6 or len(set(adjacent)) != 6:
            raise ValueError(f"Agent {agent_id} does not have six distinct neighbors")
        if agent_id in adjacent:
            raise ValueError(f"Agent {agent_id} is its own neighbor")
        if not set(adjacent).issubset(cropland):
            raise ValueError(f"Agent {agent_id} has an unknown neighbor")
        for other in adjacent:
            if agent_id not in neighbors[other]:
                raise ValueError(f"Network edge {agent_id}-{other} is not reciprocal")
    reached = {next(iter(cropland))}
    frontier = list(reached)
    while frontier:
        agent_id = frontier.pop()
        for other in set(neighbors[agent_id]) - reached:
            reached.add(other)
            frontier.append(other)
    if len(reached) != 330:
        raise ValueError("Six-neighbor network is disconnected")


def prepare(seeds=SEEDS, force=False):
    with open(BASE_ATTR, "rb") as source:
        reference = pickle.load(source)
    if not isinstance(reference, tuple) or len(reference) != 6:
        raise ValueError("Spatial agent input is not a six-item tuple")
    NETWORK_DIR.mkdir(parents=True, exist_ok=True)
    source_hash = sha256_file(BASE_ATTR)
    entries = []
    for seed in seeds:
        path = input_path(seed)
        graph_seed = seed + 100_000
        expected_neighbors = random_six_regular_neighbors(
            reference[3], graph_seed
        )
        expected = (expected_neighbors, *reference[1:])
        validate_network_tuple(expected, reference)
        if path.exists() and not force:
            with open(path, "rb") as source:
                existing = pickle.load(source)
            validate_network_tuple(existing, reference)
            if existing[0] != expected_neighbors:
                raise ValueError(f"Existing network differs from seed {seed}: {path}")
        else:
            temporary = path.with_name(path.name + ".tmp")
            with open(temporary, "wb") as target:
                pickle.dump(expected, target, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, path)
        entries.append({
            "behavior_seed": seed,
            "network_seed": graph_seed,
            "path": path.name,
            "sha256": sha256_file(path),
            "agent_count": 330,
            "neighbors_per_agent": 6,
            "connected": True,
        })
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_agent_input": BASE_ATTR.name,
        "source_sha256": source_hash,
        "schema": FIELD_NAMES,
        "unchanged_field_sha256": {
            FIELD_NAMES[index]: field_hash(reference[index])
            for index in range(1, 6)
        },
        "networks": entries,
    }
    (NETWORK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="Seed IDs; defaults to the prespecified 30")
    parser.add_argument("--force", action="store_true",
                        help="Replace previously generated network inputs")
    args = parser.parse_args(argv)
    seeds = tuple(args.seeds) if args.seeds else SEEDS
    if len(set(seeds)) != len(seeds):
        parser.error("Duplicate seed IDs")
    manifest = prepare(seeds, force=args.force)
    print(f"Validated {len(manifest['networks'])} six-item network inputs "
          f"with 330 agents each")


if __name__ == "__main__":
    main()
