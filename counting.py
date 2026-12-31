"""Stateful unique-object and directional line-crossing counting."""
from collections import Counter
from dataclasses import dataclass, field

@dataclass
class TrafficCounter:
    line_ratio: float = 0.55
    hysteresis: int = 8
    unique: Counter = field(default_factory=Counter)
    crossings: Counter = field(default_factory=Counter)
    _labels: dict = field(default_factory=dict)
    _sides: dict = field(default_factory=dict)
    _crossed: set = field(default_factory=set)

    def __post_init__(self):
        if not 0 < self.line_ratio < 1 or self.hysteresis < 0:
            raise ValueError("Invalid counting line or hysteresis")

    def update(self, detections, height):
        line = height * self.line_ratio
        occupied = Counter()
        for d in detections:
            label = d["label"]
            occupied[label] += 1
            tid = d.get("id")
            if tid is None:
                continue
            if tid not in self._labels:
                self._labels[tid] = label
                self.unique[label] += 1
            y = (d["box"][1] + d["box"][3]) / 2
            side = -1 if y < line - self.hysteresis else 1 if y > line + self.hysteresis else 0
            if not side:
                continue
            prev = self._sides.get(tid)
            if prev is not None and prev != side and tid not in self._crossed:
                direction = "down" if side > 0 else "up"
                self.crossings[(self._labels[tid], direction)] += 1
                self._crossed.add(tid)
            self._sides[tid] = side
        return occupied

    def rows(self):
        return [{"class": label, "unique tracks": count,
                 "crossed down": self.crossings[(label, "down")],
                 "crossed up": self.crossings[(label, "up")]}
                for label, count in sorted(self.unique.items())]
