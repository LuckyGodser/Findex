"""Generate a 1,000-document aviation & Python engineering corpus under `data/`."""

from __future__ import annotations

import random
from pathlib import Path

TOPICS = [
    (
        "Turbofan Gas Turbine Diagnostics",
        "High-bypass turbofan engines monitor exhaust gas temperature, rotor vibration, "
        "fuel flow, and compressor pressure ratio to detect blade stall or surge early.",
    ),
    (
        "Fly-By-Wire Flight Control Laws",
        "Modern commercial aircraft rely on triple-redundant fly-by-wire computers, air data "
        "inertial reference units, and angle-of-attack protection envelopes.",
    ),
    (
        "Python Iterators and Lazy Pipelines",
        "Generator functions yield one item at a time in constant memory, enabling streaming "
        "tokenization and inverted index construction over multi-gigabyte corpora.",
    ),
    (
        "Avionics Navigation and ADS-B",
        "GNSS satellite receivers combined with ring-laser gyroscopes and ADS-B transponders "
        "provide continuous four-dimensional trajectory tracking in controlled airspace.",
    ),
    (
        "Авіаційна безпека та експлуатація",
        "Льотна експлуатація повітряних суден потребує регулярного контролю технічного стану "
        "силових установок, гідравлічних систем та навігаційного обладнання.",
    ),
]


def main() -> None:
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    for i in range(1000):
        title, base_text = TOPICS[i % len(TOPICS)]
        extra_sentences = [rng.choice(TOPICS)[1] for _ in range(rng.randint(4, 12))]
        body = f"{title} — Report #{i:04d}\n\n{base_text}\n" + " ".join(extra_sentences) + "\n"
        (out_dir / f"doc_{i:04d}.txt").write_text(body, encoding="utf-8")

    print(f"Generated 1000 documents in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
