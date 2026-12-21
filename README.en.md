# Innate Warp–Weft Architecture (IWWA)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25505467.svg)](https://doi.org/10.5281/zenodo.25505467)

**Conceived and designed by Chen Yen Chih (Taiwan, ROC) (陳彥志), 2026-12-22 | Revision 1.3**

> **In one line**: a *testable* sensory-integration design whose key idea is that a system should know whether each piece of information was directly sensed or inferred, and how much to trust it. It is not a trained model and does not replace language or world models; it is a sensory layer that sits beside them.

## Why "Warp–Weft"

- **Warp** = the longitudinal axis of time and innateness: innate priors, body schema, memory, and value anchors — the threads that run through a lifetime and do not change lightly.
- **Weft** = the transverse interweaving of the senses: vision, hearing, smell, taste, touch, proprioception, vestibular, and interoception, inferring and compensating for one another at every moment.
- **Warp–weft interweaving** = the longitudinal threads of innateness and memory crossed by the transverse threads of present multisensory experience, weaving experience itself. Language is the symbolic channel beside the loom: it names and coordinates, but does not replace the cloth.

## Evidence status (honest)

Specification overview and preregistered claims H1–H21 are public. A numpy encoder prototype and a small reproducible benchmark (`benchmark/`) have run on **simulated** data only (masked-tactile prediction, coordinator ablation, ECE, 95% CIs). A simple ridge regression given the same reliability signals matches or beats the IWWA coordinator, so the gain is attributed to using reliability information, not the architecture. The cup-catching script is a mechanism illustration with assumed constants and is **not evidence**. Real-sensor experiments and comparisons with other multimodal models are **not done**. No claim of novelty is made for the component ideas.

## License (source-available, not open source)

- **Documents**: CC BY-NC 4.0 — read, share, adapt with attribution ("Conceived and designed by Chen Yen Chih (Taiwan, ROC)"); **no commercial use**.
- **Code**: PolyForm Noncommercial License 1.0.0 — free for non-commercial use; **commercial use requires a license**.
- **Reserved (not published)**: advanced/efficient implementations, training recipe and weights, real-data models, enterprise tools, certification suite and mark, consulting. Mostly not yet released.
- The name is not licensed for endorsement; forks must rename. No certification is offered until a trademark is registered and a conformance suite exists.
- Versions released before revision 1.3 remain under the licenses they were released with (CC BY 4.0 / Apache-2.0).

Commercial licensing: marsfb@gmail.com

Introduction video: `5e2b4e8075bd8510c4fe4e3cd8c529d36ddc15a97b60122d5ee3e58c24f4218a.mp4` (repository root, ~11 MB).
