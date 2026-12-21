# Innate Warp–Weft Architecture (IWWA)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25505467.svg)](https://doi.org/10.5281/zenodo.25505467)

**Conceived and designed by Chen Yen Chih (Taiwan, ROC) (陳彥志), 2026-12-22**

Full-sensory embodied experience with extended sensing.

Language is a 2D map; the senses are the 3D world. Prediction alone is incomplete. IWWA integrates four components: innate priors (the "genes"), full-sensory interweaving (the 3D world), the self (body schema and interoception), and language (the 2D symbolic channel), coordinated as equal-status states.

## Core claims

- Birds know how to fly and cats right themselves in a fall before any learning: some capabilities are written into the body first. An AI architecture needs an innate layer at its base.
- The senses interweave: you know the taste of iron from smelling rust, and the smell of a cockroach without eating one. Any sense can predict and imagine another.
- Sensing drives action: seeing a cup fall, the hand reaches. Behavioral limits equal sensing speed times body capability.
- Extended touch: whiskers, body hair, nails, teeth, and tools extend the body boundary beyond the skin.
- The sensing field is not a sphere: it hugs the body's contours, stronger in front, weaker behind, and changes with posture. Radiation, scattering, diffusion, and conduction each have their own field shape.
- Extended sensing ring: radar, infrared, and electromagnetic sensing as engineering extensions, with unverified claims (e.g., Wi-Fi hypersensitivity) managed in evidence tiers and tested double-blind.

## Architecture

Six layers plus two rings: body schema, innate reflexes, dynamic world model (JEPA-style), dual-state coordinator, language, planning/imagination; wrapped by a peripheral anticipatory ring (shadow, airflow, vibration before contact) and an extended sensing ring.

## Evidence status (honest boundary)

This is a design specification with a mechanism-demonstration prototype, not a trained model. In the cup-catching simulation (2,000 trials × 5 seeds per condition): full architecture 98.9%, language-only planning 36.7%, same-latency end-to-end control 42.2%, no innate priors 52.9%. Nineteen falsifiable hypotheses (H1–H19) are preregistered in PREREGISTRATION.md; any that fails will be downgraded or removed in the next version, publicly.

## Files

- `SPEC.md` — full specification (Traditional Chinese)
- `PREREGISTRATION.md` — preregistered hypotheses H1–H19
- `prototype/iwwa_prototype.py` — runnable minimal prototype
- Verification video: see the top of the Chinese README

## License

Documents: CC BY 4.0, attribution "Conceived and designed by Chen Yen Chih (Taiwan, ROC)" required. Code: Apache-2.0. The name "Innate Warp–Weft Architecture / 本能經緯架構" is not licensed for endorsement; forks must rename.

## Open Core

This project is partially open source: **ideas spread freely; implementations and trust are commercial.**

Open (CC BY 4.0 / Apache-2.0, attribution to Chen Yen Chih (Taiwan, ROC) required): full specification and theory, falsifiable claims H1–H21, minimal prototype, benchmark definitions.

Reserved (not published, commercial license): advanced implementation modules (trained sensory encoders, efficient coordinator implementation, real-data prototype), enterprise deployment and performance tools, official certification test suite and mark, consulting and custom integration.

Definition and evolution of the core theory remain with its designer, Chen Yen Chih (Taiwan, ROC). Contact the author for commercial collaboration.

> **Commercial use requires a paid license**: advanced implementations, trained weights, enterprise tools, and the certification mark of this architecture are commercially licensed; commercial use without the author's written license is not permitted. The public specification is for research and discussion; attribution to "Conceived and designed by Chen Yen Chih (Taiwan, ROC)" is required. Contact for commercial licensing: marsfb@gmail.com
