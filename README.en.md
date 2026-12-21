# Innate Warp–Weft Architecture (IWWA)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25505467.svg)](https://doi.org/10.5281/zenodo.25505467)

**Conceived and designed by Chen Yen Chih (Taiwan, ROC) (陳彥志), 2026-12-22 | Revision 1.2**

> **In one line**: a *testable* integration specification that puts innate priors, full-sensory interweaving, a body/self model, and language into one interface, with falsifiable claims written in advance. It is not a trained model, and it does not claim to have invented any of its component ideas.

Language is a symbolic channel; the senses are an embodied channel (the 2D/3D wording is an explanatory metaphor, not a formal definition).

## Core claims (design hypotheses, to be tested)

- Some capabilities are present before learning (birds fly, cats right themselves), so a model benefits from an innate-prior layer at its base.
- The senses interweave: any sense can predict another. Such predictions must be tagged as *inference* and never promoted to first-hand experience.
- Sensing drives action: behavioral limits depend on sensing speed and body capability.
- Language itself carries sensory structure (congenitally blind people can discuss color), so the claim is not that language is empty, but that it needs grounding in embodied state.

## Evidence status (honest)

- Done: specification and interfaces; a numpy sensory-encoder prototype on **simulated** data (masked-tactile prediction, coordinator ablation, ECE, 95% CIs); rule tests (H4, H20, H21).
- The cup-catching script is a **mechanism illustration only**. Latencies and noise levels per condition are assumed constants, so the success-rate gaps follow from those constants and are **not evidence**. A sensitivity sweep is included.
- Not done: real sensor data, full model training, comparison with large multimodal models.
- Hypotheses H1–H21 and their thresholds are in PREREGISTRATION.md. Results so far are exploratory; the formal locking procedure is described there.

## Relation to prior work

IWWA does not claim to be first in multisensory learning, world models, reflex/planning layering, or innate priors; all have academic precedent (verify citations against originals before use). What it offers is an integrated six-layer specification, a provenance-tagging mechanism, and a pre-written ablation protocol.

## License and commercial use

IWWA is partially open source (open core): **ideas spread freely; implementations and trust are commercial.**

- **Public parts**: documents under CC BY 4.0, code under Apache-2.0. **Both licenses permit commercial use**, with attribution to "Conceived and designed by Chen Yen Chih (Taiwan, ROC)" (Apache-2.0 also requires keeping the license and NOTICE).
- **Reserved parts (not published, separate commercial license)**: real-data trained weights, advanced implementation modules, enterprise tools, the official certification suite and mark, consulting. These are not yet released.
- **Name and mark**: the name is not licensed for endorsement; forks must rename. No certification service is offered until a trademark is registered and the conformance suite exists.
- **Governance**: definition changes in this repository are approved by the maintainer; forks may evolve independently but may not reuse the name.

Commercial licensing contact: marsfb@gmail.com

## Files

`SPEC.md`, `PREREGISTRATION.md`, `訓練結果報告.md`, `prototype/`, `LICENSE.md`, `NOTICE`, `CONTRIBUTING.md`, `CITATION.cff`, `CHANGELOG.md`
