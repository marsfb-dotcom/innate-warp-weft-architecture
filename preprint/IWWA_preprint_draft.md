# Innate Warp–Weft Architecture (IWWA): A Provenance-Tagged, Reliability-Gated Sensory Layer — Specification Overview, Preregistered Claims, and a Simulated Benchmark

**Chen Yen Chih** (Taiwan, ROC) — marsfb@gmail.com
*Draft v0.1 — 2026-12-22. Not peer reviewed.*

## Abstract

Multisensory systems fail in characteristic ways: a sensor degrades or conflicts with another, inferences are treated as observations, and uncertainty is uncalibrated. We present IWWA, a design specification for a sensory layer that sits beside existing language and perception models. Its central ideas are (i) a provenance rule that tags every piece of information as directly sensed, observed, inferred, or imagined, with the constraint that inference can never be promoted to first-hand experience; (ii) a reliability-gated coordinator that reweights modalities when one degrades; and (iii) reporting of calibrated confidence for cross-modal completion of a missing modality. We publish twenty-one falsifiable claims with numeric thresholds, written before real-data experiments, together with a small reproducible benchmark on simulated data (masked-tactile prediction). On this benchmark the gated coordinator improves over average fusion and a vision-only baseline, but a simple ridge regression that is given the same reliability signals matches or beats it. We therefore attribute the gain mainly to the use of reliability information rather than to the architecture, and we state clearly that no real-sensor results exist yet. The contribution is a specification, a provenance mechanism, a preregistration protocol, and an honest negative-leaning baseline comparison, not a validated model.

## 1. Introduction

Large language models and vision-language models are strong on symbolic tasks but do not by themselves say how a system should treat evidence that arrives from different physical senses with different, changing reliability. Robotics work on visuo-tactile and force-aware models shows that touch resolves ambiguities vision alone cannot [VT-WM; MuSe; OmniVTA; VTAM]. IWWA does not claim to be first in multisensory learning, world models, reflex/planning layering, or innate priors; all have precedent. We contribute a specification that makes provenance and reliability first-class, plus a preregistered way to test it.

## 2. Related Work

*[Verify every citation against the original before submission.]*

- **Visuo-tactile world models.** Higuera et al. introduce VT-WM, which adds touch to vision-based world models to maintain object permanence and physical plausibility under occlusion (arXiv:2602.06001). OmniVTA (arXiv:2603.19201) and VTAM (arXiv:2603.23481) are related visuo-tactile and video-tactile-action models (cited here as listed in the MuSe reference list; not yet independently checked).
- **Multisensory continual learning.** Clark et al. propose MuSe, which adds force-torque sensing to a pretrained vision policy using multi-stage fusion, multisensory future prediction, and experience replay with masked unavailable modalities (arXiv:2606.30988). Masking missing modalities is conceptually close to IWWA's masked cross-modal prediction.
- **Heterogeneous sensor fine-tuning.** Jones et al. (FuSe, ICRA 2025) extend generalist robot policies to extra sensors via language grounding (cited via MuSe's reference list).
- **Background to add after verification:** joint-embedding predictive architectures; core-knowledge accounts of innate priors; subsumption-style reflex/planning layering; Bayesian causal inference in multisensory perception; shared multimodal embeddings.

**Position.** Compared with these, IWWA's distinguishing elements are the provenance rule with a no-promotion constraint, explicit reliability-gated fusion with calibrated confidence reporting, and a preregistered claim set. These are narrower than a new world-model architecture and are not yet shown to help on real data.

## 3. Specification Overview

IWWA organizes a system into an outer early-warning ring and six layers: body schema and priors (L0), innate reflexes (L1), dynamic world model (L2), cross-modal coordination (L3), language and abstract reasoning (L4), and planning and imagination (L5), with experience memory spanning all layers. Layers exchange object-slot records that carry a source tag, a confidence value, and a provenance chain. The rule used throughout is that a derived record inherits the least direct source tag of its inputs and cannot be upgraded. Language is treated as a symbolic channel that carries some sensory structure but needs grounding in embodied state. A frozen innate core is kept separate from a learnable self-model. Further detail is in the public repository overview; implementation details of production systems are not part of this paper.

## 4. Preregistered Claims

Twenty-one claims (H1–H21) with numeric thresholds are published in the repository. We emphasise five core claims: reflex-path advantage over language-only planning with a learned same-latency baseline (H1); sample-efficiency benefit of innate priors, at least 30% fewer samples (H2); cross-modal AUROC at least 0.05 above the best single-sensor baseline with 95% CI lower bound at least 0.05 and ECE at most 0.1 (H3); provenance rule tests passing 100% (H4); and coordinator advantage under sensor conflict (H5). **Status:** all results below were produced before a timestamped lock, so we treat them as exploratory, not as preregistered outcomes. Locking is done by git tag and an independent archive version before real-data experiments.

## 5. Simulated Benchmark and Results

**Task.** Predict a 10-dimensional tactile vector from vision, audio and environment signals plus per-modality reliability; derive a contact-slip score from the prediction. Data are generated from latent physical properties through hand-designed measurement models, with dark and noisy conditions that degrade vision and audio. The reliability signal given to the coordinator is nearly an oracle for those conditions. Five seeds; 4000/2000/2000 train/test/calibration. Metrics: MSE, MSE on the dark subset, AUROC, ECE (Platt-scaled on the calibration split).

**Results (mean ± s.d. over 5 seeds).**

| Model | MSE | Dark MSE | AUROC | ECE |
|---|---|---|---|---|
| mean_predictor | 0.0794 ± 0.0010 | 0.0797 | 0.509 | 0.005 |
| ridge_concat | 0.0266 ± 0.0006 | 0.0435 | 0.761 | 0.030 |
| ridge_concat_with_rel | 0.0185 ± 0.0001 | 0.0309 | 0.777 | 0.027 |
| iwwa_average | 0.0300 ± 0.0009 | 0.0470 | 0.755 | 0.028 |
| iwwa_vision_only | 0.0842 ± 0.0029 | 0.2134 | 0.724 | 0.034 |
| iwwa_trust_gate | 0.0209 ± 0.0008 | 0.0321 | 0.776 | 0.033 |

**Findings.** (1) The reliability-gated coordinator lowers MSE relative to average fusion (paired difference 0.0091, 95% CI [0.0085, 0.0097]) and relative to vision only. (2) Its AUROC exceeds vision-only by 0.052 (95% CI [0.047, 0.058]); the lower bound is below the preregistered 0.05, so H3 is borderline, not robustly met. ECE is 0.033, within the 0.1 threshold. (3) A ridge regression given the same reliability signals reaches lower MSE than the IWWA coordinator (paired difference, ridge minus IWWA: -0.0024, 95% CI [-0.0034, -0.0014]) with indistinguishable AUROC. Without reliability inputs, ridge is worse than the coordinator. We read this as evidence that, in this simulation, the benefit comes from using reliability information, not from the encoder architecture.

## 6. Limitations

All data are simulated with hand-designed functions; the reliability signal is near-oracle; the encoder is a small linear-plus-tanh network; no comparison with large multimodal or world models; no real sensors; the cup-catching illustration in the repository uses assumed constants and is not evidence. H1, H2 and H6–H21 are untested.

## 7. Conclusion and Next Steps

IWWA is a specification and a set of testable claims, not a validated model. The next step is real synchronized multisensory data, a learned same-latency end-to-end baseline for H1, and layer-wise ablations. We invite challenges using stronger baselines on the released benchmark.

## Declarations

**Conception and design:** Chen Yen Chih. **AI-assistance disclosure:** prototype code, benchmark packaging and drafting assistance were provided by AI assistants (including Claude and another assistant); the author is responsible for the content. AI systems are not listed as authors.
**Availability:** specification overview, preregistered claims, benchmark and code are in the public repository (DOI: 10.5281/zenodo.25505467 for the archived release). **License:** documents CC BY-NC 4.0; code PolyForm Noncommercial 1.0.0; commercial use requires a license. A reserved version (real-data models, enterprise tools, certification) is not described here.
**Competing interests:** the author intends to offer commercial licenses for reserved components.

---
*給作者的備註（投稿前刪除）：1) 每條引用須開原文核對；2) arXiv 新投稿者可能需要背書（endorsement），請先查 arXiv 說明並選擇 cs.RO 或 cs.LG；3) 把鎖定預註冊的 tag／DOI 寫進第 4 節；4) 摘要中的數字以 benchmark/bench_results.json 為準。*
