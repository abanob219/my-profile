"""Deterministic fictional educational catalog and interaction generator."""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable
import numpy as np

TOPICS = ("Python", "C++", "Algorithms", "Databases", "Machine Learning", "Statistics",
          "Distributed Systems", "Data Visualization", "Linear Algebra", "Web Development")
FORMATS = ("lab", "guide", "challenge", "lecture")
LEVELS = ("beginner", "intermediate", "advanced")
RELATED = ((0,2), (1,2), (2,8), (3,6), (4,5), (4,8), (6,9), (7,5), (0,9), (3,0))
TITLES = ("Foundations", "Concepts in Practice", "Design Patterns", "Applied Workshop",
          "Worked Examples", "Building Blocks", "Hands-on Review", "Performance Lab",
          "Visual Explanations", "Capstone Challenge")

@dataclass(frozen=True)
class Resource:
    id: str
    title: str
    topics: tuple[str, ...]
    level: str
    format: str
    duration: int
    description: str

@dataclass(frozen=True)
class Event:
    user: str
    item: str
    session: int

@dataclass(frozen=True)
class Dataset:
    items: tuple[Resource, ...]
    events: tuple[Event, ...]
    seed: int
    sessions: int

    @property
    def users(self) -> tuple[str, ...]:
        return tuple(sorted({e.user for e in self.events}))

    def split(self, cutoff: int) -> tuple[tuple[Event, ...], tuple[Event, ...]]:
        if not 0 < cutoff < self.sessions:
            raise ValueError("cutoff must leave non-empty train and test sessions")
        return (
            tuple(e for e in self.events if e.session < cutoff),
            tuple(e for e in self.events if e.session >= cutoff),
        )

def generate(seed: int = 42, users: int = 120, catalog: int = 180, sessions: int = 16) -> Dataset:
    """Simulate one unique resource choice per learner per chronological session.

    Interests, format preferences and learning progression are latent simulator variables;
    recommenders never receive them. Similar learners tend to choose related resources.
    """
    if not (4 <= users <= 1000 and 50 <= catalog <= 500 and 6 <= sessions < catalog):
        raise ValueError("Require 4–1000 users, 50–500 catalog items, 6 <= sessions < catalog")
    rng = np.random.default_rng(seed)
    items, features, levels, formats = [], [], [], []
    for k in range(catalog):
        t = k % len(TOPICS)
        other = next((j if i == t else i for i, j in RELATED if t in (i,j)), (t+1)%len(TOPICS))
        ts = (TOPICS[t], TOPICS[other]) if rng.random() < .43 else (TOPICS[t],)
        lev, fmt = int(rng.integers(0,3)), int(rng.integers(0,4))
        duration = int(rng.integers(15, 120))
        title = f"{TOPICS[t]}: {TITLES[(k//len(TOPICS)) % len(TITLES)]} ({LEVELS[lev].title()} {FORMATS[fmt]})"
        items.append(Resource(f"R{k:03}", title, ts, LEVELS[lev], FORMATS[fmt], duration,
                              f"Fictional {FORMATS[fmt]} exploring {', '.join(ts)} at {LEVELS[lev]} level."))
        features.append([float(topic in ts) for topic in TOPICS])
        levels.append(lev)
        formats.append(fmt)
    x = np.array(features)
    x /= x.sum(axis=1, keepdims=True)
    quality = rng.normal(0, .4, catalog)
    events = []
    for u in range(users):
        preferences = rng.normal(-1, .35, len(TOPICS))
        center = u % len(TOPICS)
        preferences[center] += 3.0
        close = next((j if i==center else i for i,j in RELATED if center in (i,j)), (center+1)%len(TOPICS))
        preferences[close] += 2.0
        preferred_format = int(rng.integers(0,4))
        skill = int(rng.integers(0,3))
        seen = set()
        for s in range(sessions):
            target = min(2, skill + int(s >= sessions*.65))
            utility = 1.65 * (x @ preferences) + quality - .55 * np.abs(np.array(levels)-target)
            utility += .7 * (np.array(formats)==preferred_format) + rng.normal(0,.65,catalog)
            utility[list(seen)] = -np.inf
            probs = np.exp(utility - np.max(utility))
            probs /= probs.sum()
            choice = int(rng.choice(catalog,p=probs))
            seen.add(choice)
            events.append(Event(f"L{u:03}", items[choice].id, s))
    return Dataset(tuple(items), tuple(sorted(events, key=lambda e: (e.session,e.user,e.item))), seed, sessions)

def save(dataset: Dataset, path: Path) -> None:
    from dataclasses import asdict
    path.write_text(json.dumps(asdict(dataset), indent=2)+"\n", encoding="utf-8")

def load(path: Path) -> Dataset:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = tuple(Resource(**{**x,"topics":tuple(x["topics"])}) for x in raw["items"])
    events = tuple(Event(**x) for x in raw["events"])
    ids = {r.id for r in items}
    if len(ids)!=len(items) or any(e.item not in ids or not 0 <= e.session < raw["sessions"] for e in events):
        raise ValueError("Invalid dataset integrity")
    if len({(e.user,e.item) for e in events}) != len(events):
        raise ValueError("Duplicate learner-resource interaction")
    return Dataset(items, events, int(raw["seed"]), int(raw["sessions"]))
