# Innate Warp–Weft Architecture (IWWA)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25505467.svg)](https://doi.org/10.5281/zenodo.25505467)

**Conceived and designed by Chen Yen Chih (Taiwan, ROC) (陳彥志), 2026-12-22 | Revision 1.4**

> Version status: documents at formal revision 1.4; 1.5 is in development and unreleased (latest Release is v1.3.0); `SPEC.md` is the revision 1.2 full specification kept as a historical record. Preregistered claims H1–H21 are **not yet locked**; all results are exploratory.

> **In one line**: a *testable* sensory-integration design whose key idea is that a system should know whether each piece of information was directly sensed or inferred, and how much to trust it. It is not a trained model and does not replace language or world models; it is a sensory layer that sits beside them.

## What warp and weft mean

**Warp** is the longitudinal thread: innate priors, body schema, memory and value anchors carried across time. **Weft** is the transverse thread: sight, hearing, smell, taste, touch, proprioception, vestibular and interoceptive senses inferring and compensating for one another at each moment. Experience is woven where the weft crosses the warp. In engineering terms: warp = state carried across time, weft = the current sensory slice, weaving = state update, testable by ablation. Language is both the symbolic channel beside the loom and woven into the cloth — naming reshapes interpretation, so the symbolic and embodied channels ground each other bidirectionally.

## Evidence status (honest)

Specification overview and preregistered claims H1–H21 are public. A numpy encoder prototype and a small reproducible benchmark (`benchmark/`) have run on **simulated** data only (masked-tactile prediction, coordinator ablation, ECE, 95% CIs). A simple ridge regression given the same reliability signals matches or beats the IWWA coordinator, so the gain is attributed to using reliability information, not the architecture. The cup-catching script is a mechanism illustration with assumed constants and is **not evidence**. A real-data experiment has been run on the public RAVDESS audio-visual dataset (see `benchmark/round3/real_data/` and the repair round in `benchmark/round3/repair/real_data/`): with stronger visual features, FiLM fusion reached AUROC 0.917 and no longer loses to audio-only (+0.019), but the 95% CI includes 0, so **no fusion advantage is claimed**. Comparisons with other multimodal models are **not done** (only ridge/MLP baselines so far). RAVDESS is CC BY-NC-SA 4.0: used here for non-commercial research only, raw data not redistributed; reserved commercial weights must **not** be trained on it — commercial versions require commercially-licensed or self-collected data. No claim of novelty is made for the component ideas.

## License (source-available, not open source)

- **Documents**: CC BY-NC 4.0 — read, share, adapt with attribution ("Conceived and designed by Chen Yen Chih (Taiwan, ROC)"); **no commercial use**.
- **Code**: PolyForm Noncommercial License 1.0.0 — free for non-commercial use; **commercial use requires a license**.
- **Reserved (not published)**: advanced/efficient implementations, training recipe and weights, real-data models, enterprise tools, certification suite and mark, consulting. Mostly not yet released.
- The name is not licensed for endorsement; forks must rename. No certification is offered until a trademark is registered and a conformance suite exists.
- Versions released before revision 1.3 remain under the licenses they were released with (CC BY 4.0 / Apache-2.0).

Commercial licensing: marsfb@gmail.com

Intro video: `5e2b4e8075bd8510c4fe4e3cd8c529d36ddc15a97b60122d5ee3e58c24f4218a.mp4` (approx. 11 MB). `SPEC.md` is the revision 1.2 full specification kept public as a historical record; see `SPEC_OVERVIEW.md` for the current overview and `ROADMAP.md` for next steps.
