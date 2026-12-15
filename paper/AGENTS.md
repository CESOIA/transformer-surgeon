# AGENTS.md — IEEE TMC paper: decode latency and energy surrogates for mixed-precision LLMs

Read this before writing or editing anything in `paper/`. It fixes the paper's framing, what evidence exists and what
goes in each section. For code, follow the repository's root [AGENTS.md](../AGENTS.md).

Last updated 2026-12-14, when the scope was fixed: the paper builds decode-phase cost surrogates for a later
compression search, and runs no search itself. Update "Evidence status", "Decisions taken" and "Open decisions"
whenever they change.

---

## The paper in brief

- **Venue:** IEEE Transactions on Mobile Computing (TMC), regular paper.
- **Goal:** surrogate models of the decode latency and energy of mixed-precision LLMs on mobile and edge devices. They
  must be cheap enough, and rank candidates well enough, to replace device measurements inside a
  compression-configuration search. Average power follows as energy divided by time.
- **Scope:**
  - **Decode only.** Decode dominates streaming generation; back this with a measured or cited share per P (see
    "Evidence status"). TS's XNNPACK and QNN graphs take one token per call, so decode is also the one phase every
    backend can be profiled in. Prefill is future work.
  - **No search algorithm.** The search that uses the surrogates is a follow-up paper. This paper shows that the
    surrogates are ready for one: on measured held-out configurations, it checks their rankings and the
    configurations they would select under budgets (RQ4).
- **What we sell:**
  1. the surrogate, a decode cost model built for search;
  2. the profiling methodology that builds it for a new target from a few on-device measurements;
  3. its evaluation as a surrogate: accuracy, ranking, and the selections a search would make, all checked against
     measurements.
- **Transformer Surgeon (TS) is the data engine.** It deploys and measures any configuration a search could propose,
  on four backends. Present it as the reason a surrogate for the full per-layer space can be built at all, not as a
  compression-framework paper.
- **Vendor stacks are the check.** A small anchor set of configurations, deployed with ExecuTorch, Qualcomm's tools and
  TensorRT Edge-LLM, checks that the surrogate's rankings hold on production stacks. This paper deploys nothing, so TS
  plus this check is enough (see "Why Transformer Surgeon").
- **Thesis:** a measured reference configuration, a few pooled per-layer-type and KV-cache sweeps, and a small set of
  mixed configurations are enough to build a decode latency and energy surrogate for any per-layer weight and KV-cache
  precision assignment on a given device, backend and pipeline. Its rankings, and the configurations it selects under
  budgets, come close enough to measured ones for it to replace device measurements in a search, at a fraction of the
  device time. Both claims are hypotheses until RQ2, RQ4 and RQ6 confirm them.
- **Models:** Qwen. The plan default is `Qwen/Qwen2-0.5B-Instruct`; the QNN checks used Qwen2.5-0.5B.
- **Novelty, in exactly this scope:** a literature search on 2026-12-13 found no latency and energy surrogate for
  per-layer weight and KV-cache precision on mobile backends that was validated for search use. Claim the combination.
  Pairing measurements with a learned model is not new by itself (Vidur does it for LLM serving).
- **The closest work makes the same pitch.** The Price of Precision replaces byte proxies inside allocators with a
  calibrated latency model. It also covers prefill and reports results inside allocators, neither of which this paper
  does: differentiate on the points under "How we differ from The Price of Precision".

---

## Venue rules

Checked on 2026-12-14 against the [TMC Author Information page](https://www.computer.org/csdl/journal/tm/write-for-us/15075)
and the [IEEE Computer Society Author Guidelines](https://www.computer.org/publications/author-resources/authors).

| Rule | Requirement |
| --- | --- |
| Length | 12 double-column pages, including references and author biographies. Up to 18 pages are accepted, but every page past 12 incurs Mandatory Overlength Page Charges (MOPC). |
| Abstract | 100–200 words, with no mathematical expressions and no citations. |
| Template | IEEE Computer Society journal template from the IEEE Template Selector (LaTeX: `IEEEtran` with the `compsoc` option). |
| Appendices | Treated as supplemental material: separate files, never inside the main PDF. Supplemental files have no page limit. |
| Final submission | Keywords/index terms, a biography of each author in the Computer Society format, and author photos. |
| Figures | Graphs show only the axes, or at most the major grid lines. |
| Data | Archiving the underlying data in a repository with a DOI is encouraged. |

Expect reviewers to ask for measurements on real mobile devices, energy as well as latency, the method's own cost,
and a comparison with the closest prior work. Timing from the x86 QNN simulator is not a measurement. The scope adds
two questions: why decode only, and how the surrogates help a search when the paper runs none. Answer both in the
introduction.

**Page budget (12 pages)**

| Part | Pages |
| --- | --- |
| Title, abstract, introduction | 1.5 |
| Related work | 1 |
| Background and motivation | 1 |
| The surrogate | 1.5 |
| Profiling and measurement protocol | 0.75 |
| Data engine and anchor stacks | 0.75 |
| Experimental setup | 0.5 |
| Evaluation | 3 |
| Discussion and limitations | 0.5 |
| Conclusion | 0.25 |
| References and biographies | 1.25 |

---

## Sources of truth

| What | Where |
| --- | --- |
| Surrogate design: equations, experiments E0–E5, feature lists, measurement budget, research-gap table | `Hardware Cost Predictor for Compressed LLM Deployment.pdf` at the root of the main checkout. It is untracked: never commit it. It predates the decode-only scope (see "Claims to avoid"). |
| Cross-pipeline protocol, hypotheses H1–H3, targets, related-work table | Claude Doc [Evaluating the cost predictor across deployment pipelines](https://claude.ai/artifact/DN4MZTiU3knJC81FrRkQa4). Its TS-versus-vendor pairs become this paper's anchor set. |
| Experiment plans (`models/<config_id>/spec.json`) | `scripts/cost_predictor/experiment_plan.py` |
| Exports and execution features (`e_*` columns of `index_artifacts.csv`, `export_status.json`, `graph_summary.json`) | `scripts/cost_predictor/generate_models.py` |
| Fitting and held-out evaluation (reads each experiment's `results.csv`) | `scripts/cost_predictor/fit_predictor.py` |
| Toolchain internals | Root [AGENTS.md](../AGENTS.md), [docs/pipeline.md](../docs/pipeline.md), `transformersurgeon/export/` |
| Earlier checks (local notes on this machine) | `~/.config/Claude/side-session-notes/local_70b87613-34dc-4942-92bd-b9c4132fbe10/cost-predictor-pipeline-check.md` (export correctness); `~/.config/Claude/side-session-notes/local_fff585a4-ecd1-4601-bf74-aa6631f16bcb/cost-predictor-decode-only-coverage.md` (decode-only coverage, KV precisions per backend, KV-cache accuracy) |

---

## Evidence status

Never write a number that is not in this table or in a results file. Mark every missing value `\tbd{...}`.

| Item | Status on 2026-12-14 | Values |
| --- | --- | --- |
| Export correctness, every backend × KV-cache cell | Done 2026-11-30 at P = 128 on host runtimes; QNN on the x86 HTP simulator | Relative logit error against the eager twin: 0.003–0.08 with default caches, 0.02–0.12 with quantized caches |
| Decode-only plan coverage | Dry run 2026-12-07, with INT8 and INT4 KV alternatives | The plan covers every E0–E5 configuration on XNNPACK, QNN, TensorRT and ONNX (300, 292, 300 and 300 artifacts). Tiny-model E0, E2 and E3 exports at every P matched their eager twins over the decode window. Gap: QNN has no INT4 KV cache. |
| KV-cache accuracy: Qwen2-0.5B-Instruct, WikiText-2, perplexity change against float | Done 2026-12-08, fake quantization | INT8 per-row +2.9 %; INT8 calibrated per-tensor +4.9 %; TensorRT-LLM v0.16 recipe (one scale per layer) +647 %; FP8 +6.9 %; INT4 per-row +1405 % (key outlier channels round 35 % of key values to 0); NVFP4 +115 % |
| Separate key and value precisions | Implemented on `claude/cost-predictor-kv-pairs` and applied to `draft-babisant88`; not committed | Tiny-model E2 and E3 exports: 96 of 96 succeeded |
| Decode's share of streaming generation, per P (justifies the scope) | Not measured. Measure it on the anchor stacks, which run a real prefill, or cite it | — |
| On-device latency and energy | Not started | — |
| On-device harness with power logging | Not built | — |
| Anchor exports through vendor stacks | Not built | — |
| Surrogate accuracy on held-out configurations (E5) | No data | — |
| Accuracy A(c) of the selection pool, with K and V quantized inside attention (needed by RQ4) | Not started | — |

---

## Positioning

### What a compression search needs from a cost surrogate

These requirements define the gap. Refer to them by ID in this file; in the paper, state them in prose. The paper
meets them for decode, and checks R3 and R4 without running a search (RQ4, RQ6).

| ID | Requirement | Why a search needs it |
| --- | --- | --- |
| R1 | Coverage: valid for every configuration the search can propose | Searches drift to extreme configurations, such as every down_proj at INT4 |
| R2 | Fidelity: each label measured on exactly the configuration it describes | A re-quantized artifact gives the label of a different configuration |
| R3 | Ranking near the Pareto front | A search needs the right order more than a small mean error |
| R4 | Cheap queries a solver can use | Searches score thousands to millions of candidates |
| R5 | Workload awareness: prompt length P, generated tokens G and KV-cache precision | The best configuration changes with the workload |
| R6 | Latency and energy | Mobile budgets are latency per token, battery and heat |
| R7 | Low profiling cost per target | Each device × backend × pipeline needs its own surrogate |

### Related work, judged by what it gives a search

| Line of work | Examples | What it gives a search | What it misses |
| --- | --- | --- | --- |
| Cost proxies inside compression search | AMQ, ModelOpt AutoQuantize, MoFQ | Free queries (R4) | R2, R3, R5, R6. The Price of Precision found 375 of 1,242 configuration pairs ran slower with fewer bytes; Hydra found that lower precision does not reliably mean lower power. |
| Hardware or simulator in the loop | HAQ | Accurate cost | R4, R7 |
| Per-layer lookup tables | HAWQ-V3 | Cheap queries that a solver can use | Non-additive effects (fusion, CPU fallbacks) and KV-cache traffic that grows with the context: R3, R5 |
| Learned NAS latency predictors | nn-Meter, BRP-NAS, HELP, LitePred, MAPLE-Edge | Cheap queries that transfer across devices | R1 (they predict over architectures in float, not over precisions), R6, R7 (large datasets) |
| Analytical LLM cost models | LLM-Viewer, LLMCompass, EdgeProfiler | Workload awareness (R5) | R2, R3: backend effects are not modeled and nothing is measured |
| Calibrated LLM cost models | The Price of Precision, Context-Aware Precision Scheduling, LLM-PQ, APreQEL, Tu et al. | The closest match | R6 (latency only); GPUs or a single device; no KV precision; uniform interpolation (APreQEL) or a model-level choice (Tu et al.) |
| Characterization studies | Hydra, PalmBench | Real latency and energy data | No surrogate; uniform formats only |
| Deployment toolchains as data sources | ExecuTorch, Qualcomm's tools, TensorRT Edge-LLM | Production kernels | R1, R2: their own quantization recipes and only partial per-layer control |

### Research gap (draft wording)

No published surrogate of decode latency and energy does all of the following: it covers per-layer weight and
KV-cache precision on mobile CPU, NPU and embedded-GPU backends; it depends on the workload; it is cheap to profile
for a new target; and it is validated on what a search needs, namely ranking and the quality of the configurations it
selects under a budget. Building one also needs training data that vendor toolchains cannot fully produce, because
they re-quantize with their own recipes and expose only part of the per-layer space.

### Contributions (draft wording for the introduction)

Notation: w is the number of alternative weight precisions and k the number of alternative KV-cache precisions.

1. **A decode cost surrogate built for search (R3–R6).** Decode latency and energy are predicted as a measured
   reference cost, plus per-(layer type, precision) deviations and a KV-cache term, plus a small residual learned from
   configuration and compiled-graph features. It predicts every decode step G ≤ G_max from one trace per profiled P.
   The structured part is linear in layer counts, so a later search can use it in an integer program; the residual
   corrects backend effects that do not add up.
2. **A profiling protocol (R2, R7).** It needs 2 + 7w + 2k controlled configurations per target and prompt length
   (13 for w = 1, k = 2). Energy is synchronized to token timestamps, and the separability (S_KV) and non-additivity
   (D) diagnostics show where an additive model is safe.
3. **A data engine (R1, R2).** TS deploys any configuration a search could propose to XNNPACK, QNN, ONNX Runtime and
   TensorRT, unchanged, with execution features and an accuracy twin. The training data therefore covers the whole
   space a search will explore.
4. **An evaluation as a surrogate (R3).** On measured held-out configurations we report accuracy, ranking, and the
   quality of the configurations the surrogate would select under latency and energy budgets, against proxies,
   additive tables, analytical models and black-box predictors given the same measurement budget. We also check, on
   an anchor set, that rankings hold on the vendors' own stacks. Targets: an Arm CPU, a Snapdragon NPU and an NVIDIA
   Jetson GPU.

### How we differ from The Price of Precision

It makes the same pitch: a calibrated cost model in place of byte proxies inside a search. It also covers prefill,
and it reports results inside existing allocators (up to 52 % lower latency). This paper does neither, so do not
compete on phases or on search outcomes. State these differences explicitly:
- **Targets:** mobile Arm CPU, Snapdragon NPU and Jetson GPU, against its datacenter GPU, datacenter APU and laptop GPU.
- **Objectives:** energy as well as latency.
- **KV cache:** its precision is a variable, including separate key and value precisions; theirs is fixed.
- **Residual:** learned from compiled-graph execution features.
- **Diagnostics:** S_KV and D say when a cheap additive model is safe.
- **Data engine:** one configuration format deployed to every backend, with rankings checked against vendor stacks.
- **Validation:** we score the configurations the surrogate would select against measured ones (regret, budget
  violations, Pareto-front recovery); they report what allocators using their model achieved. Present the two as
  complementary, not ours as stronger.
- **Profiling cost:** report ours next to their 7–8 configurations (about 1–2 device-hours). Ours is likely larger;
  justify it.

### Why Transformer Surgeon, and what it costs

This paper deploys nothing, so it does not have to choose the pipeline that will deploy a search's pick; the search
paper makes that choice. Here, TS builds the surrogates and the anchor set is the check. That is enough:
- For configurations a vendor stack can express, the anchor set measures whether TS's rankings hold there.
- For configurations no vendor stack can express, TS is the only pipeline that can deploy them, so its surrogate is
  the right one.
- The method does not depend on TS: `fit_predictor.py` fits any pipeline's measurements. If the rankings disagree on
  the anchor set, the bias is measured, and the remedy is to profile the vendor stack itself. Profiling one vendor
  stack fully would show this directly (see "Open decisions").

TS is the better source of training data for these reasons:
- **Coverage (R1):** any per-layer mix of weight precisions and KV-cache precisions, including separate key and value
  precisions; LRD and pruning are available for later work. Vendor flows offer a few largely uniform recipes (8da4w in
  ExecuTorch, 16a4w in Qualcomm's flow, W4A16 AWQ in TensorRT-LLM) and only partial per-layer control.
- **Fidelity (R2):** the per-layer configuration (bits, granularity, group size, scales) reaches every artifact
  unchanged, while vendor flows re-quantize with their own recipes and calibration. Report the two known exceptions:
  QNN's all-fixed-point profile runs float layers at 16 bits, and "FP16" layers run in FP32 on XNNPACK.
- **One model for both objectives:** every artifact has an eager PyTorch twin, so the accuracy a search optimizes
  belongs to exactly the model whose cost was measured.
- **Same model on every backend:** one configuration ID is the same model on all four backends, and attention, KV
  layout and normalization are explicit options. The structured coefficients therefore reflect the hardware and
  compiler, not differences in model code or quantization.
- **Uniform execution features:** `graph_summary` reports partitions, fallbacks, Q/DQ and conversion operations,
  kernels and KV-cache reads on every backend. These feed the residual.
- **Automation:** one scripted campaign per backend (plan → export → manifest → index) produces hundreds of artifacts.

State its costs as limitations:
- **Pessimistic absolute costs:**
  - Attention is a generic MatMul/Softmax/MatMul.
  - On XNNPACK, ONNX Runtime and TensorRT, a quantized KV cache is dequantized by separate operations before attention.
  - QNN, with a native fixed-point cache, is the least affected.
  - The anchor set measures how much this changes the rankings.
- **Decode only:** TS's XNNPACK and QNN graphs take one token per call. Its ONNX Runtime and TensorRT graphs could
  prefill, but decode only keeps the four backends comparable.

For the search paper: if its picks will be deployed with vendor stacks only, train on those stacks instead. The search
space then shrinks to what each vendor can express, and TS drops out. If a vendor offers only a few recipes, measuring
them all is cheaper than building a surrogate.

### Closest work and the difference to state

Use one sentence per work in the paper. Rows without a link were not opened in the 2026-12-13 search: read the
primary source before citing them.

| Work | What it does | Difference to state |
| --- | --- | --- |
| [The Price of Precision](https://arxiv.org/abs/2610.15629) (Oct 2026), the closest | Per-layer mixed-precision latency model, calibrated per model, device and serving stack from 7–8 configurations (about 1–2 device-hours). Predicts across phase, batch size and context length, and replaces byte proxies inside existing allocators (up to 52 % lower latency). | See "How we differ from The Price of Precision". |
| [Context-Aware Precision Scheduling](https://arxiv.org/abs/2610.15640) (Oct 2026) | Timing model over precision and context length; switches weight precision as the context grows and counts quantized-KV error in the accuracy budget. | One laptop GPU, latency only. |
| [Tu et al.](https://arxiv.org/abs/2607.21602) (May 2026) | Phase-aware latency predictor over hardware, runtime, model and prompt, with calibration for transfer across devices; evaluated on Pixel 8 and 8 Pro. | Screens models: the quantization format is one descriptor, with no per-layer choice. No energy. We predict over per-layer assignments of one fixed model. |
| [APreQEL](https://arxiv.org/abs/2603.23575) (Mar 2026) | Per-layer quantization-type assignment for edge LLMs. Estimates mixed-configuration latency by interpolating uniform measurements, assuming every layer contributes equally. | One device, one backend, no energy. We measure per-type effects inside the full model and correct non-additive effects. |
| [Hydra](https://arxiv.org/abs/2608.25053) (IISWC 2026) | Latency, power and energy across three Jetson generations, two backends (HF Transformers, llama.cpp) and five formats. | Characterizes uniform formats; no surrogate. |
| [MAPLE-Edge](https://arxiv.org/pdf/2204.12950), [LitePred](https://www.usenix.org/system/files/nsdi24-feng-chengquan.pdf) | Latency predictors tested across runtimes and platforms. MAPLE-Edge's lookup-table baseline worked on TFLite but failed on TensorRT. | CNNs in float, latency only. The only cross-runtime predictor validation found. |
| HAQ, HAWQ-V3 | Hardware-aware mixed precision. HAQ takes latency and energy from a hardware simulator for every candidate; HAWQ-V3 sums per-layer latencies from a lookup table inside an integer program. | We measure each layer type inside the full model, model the KV cache, predict energy, and correct non-additive compiler effects. Our structured part keeps HAWQ-V3's solver-friendly form. |
| nn-Meter, BRP-NAS, HELP | Learned latency predictors over architectures, mostly float models. | We predict over precision assignments of one fixed model under a workload. nn-Meter infers fusion; we read fusion and partitioning from the compiled graph. HELP and LitePred transfer across devices, while we profile each target from scratch: state it as a limitation. |
| LLM-Viewer, LLMCompass, EdgeProfiler; PalmBench | Analytical or modeled costs; PalmBench benchmarks uniform configurations. | Ours is measured, per layer, with energy, on several targets. |
| AMQ, ModelOpt AutoQuantize, MoFQ | Mixed-precision search with average bit width as the cost. MoFQ picks INT or FP per layer and assumes no hardware overhead at equal bit width. | Our surrogate is the measured cost function these searches lack (plugging it into one is the follow-up paper), and it tests MoFQ's no-overhead assumption on each target. |
| [LLM-PQ](https://arxiv.org/pdf/2403.01136) | Phase-aware partitioning and mixed precision on heterogeneous GPU clusters, with a regression latency model. | Datacenter GPUs, latency only. |
| Vidur | LLM-serving simulator that pairs profiled operators with a learned model. | Shows that measurement plus learning is not new by itself; claim the combination. |

### Table 1 of the paper: capability matrix

Draft only. "Verify" cells need the full paper. In our row, ✓ marks what the code already does and "planned" marks
what needs results. Before submission, back every "planned" cell with results or remove the claim. Keep the Phases
column even though our row says decode only: the scope is stated, and dropping the column would look like hiding it.

| Work | Per-layer precision | KV-cache precision | Measured | Energy | Phases | Several targets | Validated for search use | Rankings checked across stacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| APreQEL | ✓ | verify | uniform configurations only | ✗ | decode only | ✗ | verify | ✗ |
| Tu et al. | ✗ (model identity) | verify | ✓ | ✗ | ✓ | ✓ | model screening | ✗ |
| AMQ | ✓ | verify | final models only | ✗ | decode throughput | 2 GPUs | proxy cost | ✗ |
| MoFQ | ✓ (INT vs FP) | verify | ✗ | ✗ | ✗ | ✗ | no cost model | ✗ |
| LLM-Viewer, EdgeProfiler | ✗ (uniform) | verify | modeled | modeled (EdgeProfiler) | ✓ | via specifications | ✗ | ✗ |
| PalmBench | ✗ (uniform) | verify | ✓ | ✓ | partly | ✓ | ✗ | ✗ |
| Hydra | ✗ (uniform) | verify | ✓ | ✓ | ✓ | ✓ | ✗ | measured only |
| The Price of Precision | ✓ | ✗ | ✓ | ✗ | ✓ | ✓ (GPU, APU) | ✓ inside allocators, latency | ✗ |
| MAPLE-Edge, LitePred | ✗ (float CNNs) | n/a | ✓ | ✗ | n/a | ✓ | verify | ✓ latency, CNNs |
| This work | ✓ | ✓ (key/value pairs too) | planned | planned | decode only | planned (exports exist for four backends) | planned: ranking and selection regret, no search run | planned (anchor set) |

### Claims to avoid

- "The first cost model for mixed-precision LLMs", or "the first to replace byte proxies in a search": The Price of
  Precision came earlier.
- "The first to learn a residual over a measured baseline."
- Surrogate quality in mean error alone. Always report ranking and selection regret as well.
- "Valid for production stacks", unless the anchor set shows that the rankings hold there.
- "Power" when energy is meant. Model energy and derive power.
- Prefill, time to first token or end-to-end latency: the surrogates cover decode only. The design PDF's research-gap
  table marks our work as covering prefill and decode, and counts "decode only" against APreQEL: copy neither.
- Any search outcome, such as "finds faster configurations" or "improves the search": this paper runs no search. Say
  what RQ4 measures, the configurations the surrogate would select among measured ones.
- "Decode dominates" without the measured or cited share, and without the range of P and G it holds for.
- Heterogeneous compression (LRD, pruning) as a contribution. TS supports it, but the plan and the surrogate vary only
  precision; claim it only once it has been evaluated.
- A smaller profiling cost than The Price of Precision.
- Any comparison taken from an abstract. The current comparison used abstracts, plus The Price of Precision's setup
  section.

---

## Section-by-section plan

Each entry gives what to add from what is already established, the exhibits, and what to avoid.

### Title

- Name the object, the outputs, the phase and the setting; leave the toolchain's name out. Do not promise a search
  result: "for compression search" reads as one, "search-ready" does not but needs RQ4 behind it.
- Candidates:
  - "Decode Latency and Energy Surrogates for Mixed-Precision LLMs on Mobile Devices"
  - "Measure Little, Rank Well: Decode Cost Surrogates for Mixed-Precision LLMs on Mobile Devices"
  - "Search-Ready Latency and Energy Surrogates for Mixed-Precision LLM Decoding on Mobile Devices"

### Abstract (100–200 words, no math, no citations)

- Order: the search problem → why proxies and measurement fail → the surrogate and its scope → the data engine → the
  evaluation → numbers.
- Skeleton; fill the brackets from results only:

  > Compressing an LLM for a mobile device means choosing a precision for each layer's weights and for the KV cache,
  > trading accuracy against latency and energy. A search over these choices needs each candidate's cost on the
  > target, yet bit width and model size mis-rank candidates, and measuring each one is impractical. We present
  > surrogates that predict the latency and energy of decoding, the phase that dominates streaming generation, for any
  > per-layer precision assignment and at every decode step, from [13] controlled on-device measurements per prompt
  > length. Each surrogate adds measured per-layer-type and KV-cache deviations to the cost of a reference
  > configuration, and corrects the sum with a residual learned from the compiled graph. A deployment pipeline that
  > exports any configuration unchanged to four mobile backends supplies the training data. On [an Arm CPU, a
  > Snapdragon NPU and an NVIDIA Jetson GPU] with [Qwen2.5-0.5B], the surrogates rank held-out configurations with a
  > Kendall's tau of [X] and predict their cost within [Y] %. At a fixed accuracy, the configurations they select cost
  > within [Z] % of the measured best, against [W] % for bit-width proxies, and their rankings hold on the vendors'
  > own stacks.

- Keep "the phase that dominates streaming generation" only if the decode-share row of "Evidence status" backs it.

### Index Terms

Mobile computing; on-device inference; large language models; mixed-precision quantization; KV-cache quantization;
hardware-aware compression; surrogate modeling; latency prediction; energy modeling.

### 1 Introduction (about 1.25 pages)

Add, in this order:
1. On-device LLMs and their budgets: latency per token, energy per token (battery) and thermal limits. Compression
   search picks a precision per layer, and the space is huge. Qwen2-0.5B has 168 linear layers (24 decoder layers × 7
   projections), so three weight precisions give 3^168 ≈ 10^80 assignments before any KV-cache choice.
2. The search needs a cost signal that is cheap, faithful, workload-aware and ranks candidates correctly (R1–R7, in
   prose).
3. Existing signals fail:
   - proxies mis-rank: The Price of Precision measured 375 of 1,242 configuration pairs that ran slower with fewer
     bytes (GPUs), and Hydra found that lower precision does not reliably mean lower power (Jetson);
   - measuring every candidate costs an export and a device run each;
   - lookup tables miss non-additive effects;
   - NAS predictors predict over architectures, not precisions;
   - LLM cost models are GPU-only and latency-only.
4. A second obstacle is the data. A surrogate for the per-layer space needs every configuration deployed faithfully on
   each backend, which vendor toolchains cannot do.
5. Our approach in one paragraph: the surrogate, its profiling protocol, the data engine and the anchor check.
6. The scope, stated plainly:
   - decode only, justified by its share of streaming generation (the TS reason belongs in section 9);
   - no search: the surrogates are built and checked for a search that a follow-up paper develops, and RQ4 shows what
     a search would select with them.
7. Contributions: "Contributions" above.
8. Headline results with numbers (`\tbd`).

Avoid a production claim not backed by the anchor set, and any claim about search outcomes.

### 2 Related Work (about 1 page)

- Place it right after the introduction, so reviewers see the gap before the method.
- Write one paragraph per line in "Related work, judged by what it gives a search":
  - cost signals in compression search (proxies, hardware in the loop, lookup tables);
  - learned latency predictors;
  - LLM cost models;
  - characterization studies;
  - deployment toolchains as data sources.
- Take one sentence per work from "Closest work and the difference to state".
- End with Table 1 and the research-gap statement.

### 3 Background and Motivation (about 1 page)

Add:
- **Compression search.** Maximize accuracy under latency and energy budgets, or search the Pareto front of all three.
  The cost function is evaluated once per candidate. This paper builds that cost function; the search is future work.
- **Inference phases on device.** Prefill processes the P-token prompt; decode generates one token per step. The KV
  cache grows with the context, so decode is memory-bound and its cost grows with P. Give decode's share of streaming
  generation per P, measured on the anchor stacks or cited, and say where it stops dominating (long prompts with short
  answers). This share is why the paper models decode.
- **Mixed precision.**
  - Weights: per-channel and per-group INT8/INT4, and FP16.
  - KV cache: per-row run-time scales cost 2 bytes per row (+3 % at INT8) and keep accuracy (INT8 +2.9 % perplexity,
    against +647 % for a static one-scale-per-layer recipe).
  - Keys have outlier channels, so per-row INT4 fails (+1405 %).
- **Deployment pipelines.** Each runs export, then lowering by a backend partitioner or compiler, then a runtime:
  - ExecuTorch for XNNPACK and QNN produces a `.pte`, with ExecuTorch's CPU kernels as the fallback;
  - ONNX Runtime runs the ONNX graph directly;
  - TensorRT builds one engine from ONNX and has no fallback.

  Cost arises in the delegated partitions, CPU fallbacks, Q/DQ and layout conversions, fusion breaks and kernel
  choice.
- **Motivation exhibits** (need E1, E2 and a few E4 runs on one device):
  - O1, the lead exhibit: proxies mis-rank on mobile backends. Plot weight bytes against measured decode cost and
    report the proxy's Kendall τ.
  - O2: per-type deviations δ differ by projection type and P.
  - O3: a quantized KV cache can add decode time when it is dequantized before attention (ΔT_KV > 0).
  - O4: the same configurations rank differently on different backends, so each target needs its own surrogate.

### 4 The Surrogate (about 1.5 pages)

Add:
- **Formulation.** c = (b_1, …, b_L, b_KV), where b_KV may be a key/value pair; target h = (device, backend,
  pipeline); outputs: decode latency T and energy E at each profiled P, for every G ≤ G_max.
- **Reference surface.** Uniform INT8 weights with the backend's default KV cache: F32 on XNNPACK, INT16 on QNN, F16
  on ONNX Runtime and TensorRT. Per-token timestamps give T_ref and E_ref for every G ≤ G_max from one trace.
- **Structured deviation.**
  - The pooled forward sweeps (E1) change every layer of type τ to precision b; dividing by N_τ gives the per-layer δ.
  - The KV sweep (E2) changes only b_KV, at reference weights.
  - The coefficients are measured per P and target; they are not universal constants.
- **Diagnostics.** S_KV comes from E3, the KV sweep repeated at uniform W4. The reverse-sweep diagnostic D_τ,b is
  optional. Neither is folded into δ: what they reveal is left to the residual.
- **Residual.** One per-token decode residual per target h and profiled P, averaged over the decode window. GBDT or
  Ridge learns it from f(c) and e. δ and ΔT_KV are frozen before the residual is trained. G is not a learned input; it
  only scales the residual.
  - f(c): precision counts per projection type, weight bytes, low-bit fraction, precision transitions along the
    execution order, KV precision, and estimated kernel-family transitions.
  - e: delegated partitions, CPU fallbacks, conversion operations, Q/DQ operations, fusion breaks and kernel-family
    switches.
- **Energy and power.** Energy uses the same construction, with E in place of T. Power is a ratio and does not add up
  over layers, so do not model it directly: report the average decode power as p̄ = E/T.
- **Budget.** Per target and P, the controlled part needs 2 + 7w + 2k configurations: E0 1, E1 7w, E2 k, E3 k + 1.
  Then come the mixed configurations: E4 (default 40) and E5 (default 15).
- **Operating points.** Predictions exist only at the profiled P and for G ≤ G_max. There is no interpolation across
  P, targets or precisions.
- **Interface to a later search** (a design property; this paper runs no search). One paragraph:
  - The structured part is linear in N_τ,b, so an integer program, a knapsack formulation or a differentiable
    relaxation can use it directly.
  - A search's inner loop can use R(f(c)) (`--residual-inputs f`). e needs an export, so it serves only to re-rank
    finalists.
  - RQ3 reports the accuracy of R(f(c)) alone, and RQ6 the query time.
- **Why structure rather than a black box.** Each reason needs an experiment in section 8:
  - fewer measurements;
  - reliability at the extreme configurations a search can pick (E1 measures, for example, every down_proj at INT4);
  - a new target needs only a few controlled runs;
  - interpretable coefficients.

Equations (decode; energy replaces T with E). They keep the design document's "dec" superscripts; the paper may drop
them once it has stated the scope:

```latex
T^{\mathrm{dec}}(c,P,G,h) = T^{\mathrm{dec}}_{\mathrm{ref}}(P,G,h) + \Delta T^{\mathrm{dec}}_{\mathrm{comp}}(c,P,G,h)
                          + G\,R^{\mathrm{dec}}_{h,P}\big(f(c),e\big)

\Delta T^{\mathrm{dec}}_{\mathrm{comp}}(c,P,G,h) = \sum_{\tau}\sum_{b \neq b_{\mathrm{ref}}} N_{\tau,b}(c)\,\delta^{\mathrm{dec}}_{\tau,b}(P,G,h)
                                               + \Delta T^{\mathrm{dec}}_{\mathrm{KV}}(b_{\mathrm{KV}},P,G,h)

\delta^{\mathrm{dec}}_{\tau,b}(P,G,h) = \frac{1}{N_\tau}\sum_{j=0}^{G-1}
    \big[t_{\mathrm{dec}}(c_F,P,j,h) - t_{\mathrm{dec}}(c_{\mathrm{ref}},P,j,h)\big]

S_{\mathrm{KV}}(b_{\mathrm{KV}},P,h) = \Delta T_{\mathrm{KV}}(b_{\mathrm{KV}},P,h;\,c_{W4})
                                     - \Delta T_{\mathrm{KV}}(b_{\mathrm{KV}},P,h;\,c^{\mathrm{ref}}_{W})

r^{\mathrm{dec}} = \frac{1}{G_{\max}}\Big(T^{\mathrm{dec}}_{\mathrm{meas}}(G_{\max}) - T^{\mathrm{dec}}_{\mathrm{struct}}(G_{\max})\Big)

\bar{p} = E^{\mathrm{dec}} / T^{\mathrm{dec}} \quad \text{(average decode power)}
```

Exhibits: a figure of how the surrogate is built (reference surface → structured deviation → residual) and where a
later search would query it, and a table of E0–E5 with each one's purpose, configurations and the quantities it
yields.

### 5 Profiling and Measurement Protocol (about 0.75 page)

This protocol is part of the contribution: present it as reusable. Add:
- **Device state:** power mode, and clocks fixed where the platform allows; thread count and core affinity; background
  services, radios and screen off; power supply; ambient temperature.
- **Power:**
  - use an instrument whose sampling resolves a decode step (table below);
  - synchronize the samples with the token timestamps (shared clock or sync marker);
  - measure idle power in the same setup;
  - state the energy boundary: whole device or rails, idle subtracted or not.

  | Platform | Power source | Note |
  | --- | --- | --- |
  | NVIDIA Jetson | The module's built-in power monitors, read through tegrastats or sysfs | Check that the sampling rate resolves one decode step |
  | Snapdragon phone or development kit | External power monitor with battery bypass | The phone's battery gauge is too coarse for per-token energy |
  | Arm CPU | As for the phone, or an external meter on a board | — |

- **Harness:** one per runtime, the same for TS and anchor artifacts. It warms up and fills the KV cache with the
  P-token prompt: one token per call in TS's XNNPACK and QNN graphs, while the anchor stacks run their own prefill. It
  then decodes G_max tokens greedily and timestamps every step. Only the decode steps are labels; the anchor stacks'
  prefill timings also give the decode share (section 3).
- **Pilot:** E0 and a few E1 configurations at one P, at least five repetitions each. The run-to-run spread sets the
  repetition count R and confirms that per-type effects exceed the noise.
- **Campaign:**
  - randomize the order within blocks;
  - measure a configuration's TS and anchor artifacts close together in time, from the same starting temperature;
  - log temperature, clocks and throttling;
  - re-measure E0 at the start and end of each block, and repeat any block whose reference drifted beyond the pilot
    noise.
- **Labels:**
  - `results.csv` holds `decode_trace_ms`, `decode_energy_trace_j` and `thermal_throttled`. Leave `prefill_ms` and
    `prefill_energy_j` blank: `fit_predictor.py` then fits and predicts decode only.
  - Per-step energy is the power trace integrated between consecutive token timestamps. With a slow sensor, report
    energy only for larger G.
  - Throttled runs are dropped unless `--keep-throttled` is given, and the fit uses the median per step.

Exhibit: power samples aligned with token timestamps over one decode window.

### 6 Data Engine and Anchor Stacks (about 0.75 page)

Show how the engine works; the argument for it belongs in the introduction and related work ("Why Transformer
Surgeon"). Add:
- **Pipeline.** `convert_for_export` builds a frozen, already-compressed graph, whose weight-dependent geometry is
  resolved once at conversion. One conversion feeds:
  - XNNPACK and QNN, through ExecuTorch (`.pte`);
  - ONNX Runtime, through `torch.onnx.export` with dynamo;
  - TensorRT, through ONNX and then an engine.
- **Checks:** an eager twin per artifact, with the correctness numbers from "Evidence status".
- **Execution features:** `graph_summary` produces e for every artifact.
- **KV-cache quantization:** per-row run-time scales, with separate key and value precisions.
- **Campaign scripts:** `experiment_plan.py` → `generate_models.py` → on-device harness → `fit_predictor.py`, which
  reports three levels: reference, structured and full. Static-cache graphs use max_cache_len = round_up(P + G_max,
  128).
- **Anchor stacks:**
  - XNNPACK: ExecuTorch's LLM export with per-module torchao configurations. It shares torchao's linear quantizer and
    XNNPACK's kernels with TS, so the comparison isolates the attention and KV-cache implementation.
  - QNN: ExecuTorch's Qualcomm LLM scripts, or Qualcomm's own tools, with per-layer quantizer annotations. Check
    Qwen2.5 support.
  - TensorRT: TensorRT Edge-LLM on the Jetson, with ModelOpt per-layer configurations where supported.
  - An anchor export script reads each `spec.json` and writes the same folder layout and `index_artifacts.csv`.
  - The anchor set holds configurations both pipelines can express: E0–E3 plus a few mixed ones, measured at the same
    P and G_max as TS.
  - Optional (see "Open decisions"): profile ExecuTorch on XNNPACK through E0–E5, within what it can express, and fit
    it with the same `fit_predictor.py`.

Avoid a flag-by-flag description, and anything not needed to reproduce the measurements.

### 7 Experimental Setup (about 0.5 page)

Add:
- **Targets table**, as in the evaluation doc: backend, device, TS export, anchor export and the anchor's per-layer
  control. The devices are an Arm CPU (to choose), a Snapdragon SoC (`--soc-model`, default SM8650) and an NVIDIA
  Jetson (to choose).
- **Models:** see "Open decisions".
- **Workload:** P ∈ {128, 512, 2048, 8192}; G_max = 128; G ∈ {1, 8, 32, 128} for reporting; batch size 1; greedy
  decoding; one fixed prompt per P.
- **Configurations:**
  - Weights: INT8 reference, with FP16 and INT4 as alternatives (`--weight-alts 16 4`).
  - KV cache: the backend default as reference, plus every precision the backend supports, uniform and as key/value
    pairs.
  - FP8 and NVFP4 are out of scope ("Decisions taken").
  - QNN has no INT4 KV cache.
- **Selection setup for RQ4 (no search is run):**
  - Pool: measured configurations that no fit used, namely E5 and E3's uniform-W4 configurations (S_KV is only
    reported). `fit_predictor.py` scores E4 and E5 today; scoring E3 needs a small change.
  - Accuracy A(c): perplexity on the eager twin, with K and V quantized inside attention on sequences as long as the
    profiled contexts (otherwise KV compression looks free). Add a downstream task if space allows.
  - Cost-minimizing rule: among pool configurations whose measured accuracy meets a threshold, pick the one with the
    lowest predicted cost, and compare its measured cost with the measured best (cost regret).
  - Accuracy-maximizing rule: among configurations predicted to meet a latency or energy budget, pick the most
    accurate, and compare it with the most accurate one that really meets the budget (accuracy regret). Count how often
    the pick exceeds the budget when measured.
  - Thresholds and budgets: fixed quantiles of the pool's measured values, per P, G and metric, with the quantile
    levels chosen before the measurements.
- **Surrogate baselines:**
  1. Average bit width or weight bytes, linearly fitted to measurements.
  2. An additive per-layer table: our structured level without the residual (HAWQ-V3's assumption).
  3. Uniform interpolation in the style of APreQEL.
  4. An analytical roofline model in the style of LLM-Viewer.
  5. A black-box GBDT on f(c), trained on the same number of measurements.
  6. A per-format calibrated model in the style of The Price of Precision, if it can be reproduced.
  7. The measured costs of the pool, as the oracle for regret.
- **Metrics:**
  - surrogate: MAPE and median absolute percentage error per P, G and metric; Kendall τ and Spearman ρ; top-k
    overlap;
  - selection: cost regret, accuracy regret and the budget-violation rate; top-k recall of the measured best; and how
    much of the measured accuracy–cost Pareto front the predicted front recovers (hypervolume ratio);
  - transfer: Kendall τ between TS and anchor costs, the cost ratio per configuration, and sign agreement of δ and
    ΔT_KV;
  - bootstrap confidence intervals over configurations.

  Fix the thresholds before the first measurement, and keep E5 unseen until the end.

### 8 Evaluation (about 3 pages)

Organize by research questions:
- **RQ1. What do the profiling sweeps reveal?** δ per type and P; ΔT_KV against P (does a quantized cache save or
  cost decode time?); S_KV and D (where execution is additive).
- **RQ2. How accurate is the surrogate, and how well does it rank?** E5 error of the three levels per P and G, for
  latency and energy, against the baselines.
- **RQ3. What does each part contribute?** Ablations of:
  - structure against a black box at an equal budget;
  - the residual inputs, f(c) against f(c) and e;
  - the residual model: GBDT, Ridge, mean or none;
  - the E4 size, as a sample-efficiency curve;
  - accuracy on extreme configurations: E3's uniform-W4 configurations, which no fit uses.
- **RQ4. Is it ready for a search?** No search is run. On the selection pool (section 7), compare every surrogate and
  baseline on:
  - the cost regret and accuracy regret of the configuration it selects, and its budget-violation rate;
  - top-k recall of the measured best configurations;
  - recovery of the measured accuracy–cost Pareto front.

  The rest of search use follows from the design: the structured part is linear (section 4), and RQ6 gives the query
  time.
- **RQ5. Do its rankings hold on vendor stacks?** On the anchor set, report:
  - Kendall τ of the measured costs between TS and the anchor stack;
  - the cost ratio per configuration, which sizes TS's implementation bias;
  - whether δ and ΔT_KV have the same sign on both.

  Optionally, predict anchor costs from the TS surrogate plus a correction fitted on k anchor configurations, and plot
  the error against k.
- **RQ6. What does it cost?** Device-hours to profile a target, compared with The Price of Precision's 1–2
  device-hours; time per query, with f(c) only and with e; export time when e is needed.

Keep one main accuracy table; give each RQ its own figure.

### 9 Discussion and Limitations (about 0.5 page)

State each limitation with its mitigation:
- **Decode only.** Prefill (time to first token) is not modeled, because TS's XNNPACK and QNN graphs take one token
  per call. Decode's measured share bounds what this leaves out. TS's ONNX Runtime and TensorRT graphs and the anchor
  stacks can prefill, so a prefill surrogate is future work.
- **No search.** RQ4 shows what a search would select among measured configurations, not how a search behaves over
  the full space. The follow-up paper runs one.
- **A surrogate describes one pipeline.** The target h includes the pipeline; RQ5 measures how far its rankings carry
  over.
- **TS's implementation bias.** Absolute costs may be pessimistic, and ΔT_KV may even be positive (see "Why
  Transformer Surgeon"). Faster kernels exist (ExecuTorch's `custom_sdpa`; TensorRT Edge-LLM's XQA attention and INT4
  GEMM plugins), but they do not work with TS's quantized caches, and the pipeline's profiles do not enable them.
- **Static caches.** TS graphs read every slot up to round_up(P + G_max, 128); anchor stacks may read only the live
  context.
- **Coverage.** QNN has no INT4 KV cache; FP8 and NVFP4 are excluded.
- **Operating points.** No interpolation across P, and G ≤ G_max. Each target is profiled from scratch; HELP and
  LitePred transfer across devices, which is future work here.
- **A search's inner loop would use f(c) only,** because e needs an export; RQ3 reports what that costs in accuracy.
- **Measurement.** Sensor resolution and synchronization, thermal state and DVFS.
- **Accuracy side.** The KV-cache accuracy so far comes from fake quantization and WikiText-2 perplexity.

### 10 Conclusion (about 0.25 page)

Restate the thesis with the headline numbers and one limitation. Future work: the search algorithm that uses the
surrogates (the follow-up paper), a prefill surrogate, transfer across devices, interpolation over P, production
attention kernels, heterogeneous compression (LRD, pruning) and larger models.

### Supplemental material (separate files)

- Full E0–E3 tables per target and P, as laid out in the design document.
- Feature definitions (the design document's Appendix A).
- The per-cell export-correctness table and the KV-cache accuracy details.
- Settings:
  - software versions from `environment.yml` (torch 2.14.1, transformers 5.22.1, torchao 0.18, ExecuTorch 1.5.1,
    ONNX 1.23, ONNX Runtime 1.31, TensorRT 11.4), the QNN SDK version, and the anchor stacks' versions;
  - device settings and the energy boundary;
  - the repetition count R and the discarded runs.
- The artifact: plans, `results.csv` files, fitted surrogates and scripts, archived with a DOI.

### Biographies

Use the Computer Society format: role, institution, three research interests, highest degree, membership, contact.
Photos go in the final submission.

---

## Notation

Use 𝒫 (`\mathcal{P}`) for the set of profiled prompt lengths; the design document writes ℵ. P is the prompt length,
so never use P for power: write p̄. Every cost below is a decode cost. Keep every other symbol as the design document
defines it.

| Symbol | Meaning |
| --- | --- |
| c = (b_1, …, b_L, b_KV) | Configuration: the weight precision of each linear layer and the KV-cache precision (b_KV may be a key/value pair) |
| L | Number of linear layers (168 for Qwen2-0.5B) |
| τ | Projection type: q, k, v, o, gate, up, down |
| N_τ,b(c) | Number of layers of type τ at precision b |
| P ∈ 𝒫 | Prompt length, from the profiled set |
| G ≤ G_max | Generated tokens |
| h | Target: (device, backend, pipeline) |
| T_ref, E_ref | Reference decode surface for latency and energy |
| δ_τ,b | Per-layer decode deviation of type τ at precision b |
| ΔT_KV | Decode deviation for changing the KV-cache precision |
| R_h,P | Per-token decode residual |
| f(c), e | Configuration features and execution features |
| S_KV, D_τ,b | Weight–KV separability and non-additivity diagnostics |
| p̄ = E/T | Average decode power |
| A(c) | Accuracy of configuration c, measured on its eager twin with K and V quantized inside attention |
| w, k | Numbers of alternative weight and KV-cache precisions |

---

## Decisions taken

| Date | Decision |
| --- | --- |
| 2026-12-07 | Low-power targets: FP8 and NVFP4 are out of scope (NVFP4 also needs a Blackwell GPU). |
| 2026-12-14 | Decode only. |
| 2026-12-14 | No search algorithm. The surrogates' readiness for search is shown on measured configurations (RQ4); the search is a follow-up paper. |
| 2026-12-14 | TS builds the surrogates and the vendor stacks are the check (anchor set). The pipeline that deploys a search's pick is chosen in the follow-up paper. |

---

## Open decisions

1. **Whether to profile one vendor stack fully** (ExecuTorch on XNNPACK, E0–E5 within what it can express), to show
   that the method does not depend on TS. It costs a second campaign on one target.
2. **Devices and power instruments**, the energy boundary and the idle subtraction.
3. **Models and sizes:** Qwen2-0.5B-Instruct (the plan default) or Qwen2.5-0.5B, plus a larger size for generality.
4. **The selection pool for RQ4.** E5 holds 15 configurations per target and P by default (`--e5-count`), few for
   top-k and Pareto checks. Enlarge E5, at the cost of device time at every P, or report these checks with
   cross-validation over E4 and E5.
5. **The accuracy measure A(c):** perplexity only, or a downstream task too.
6. **How to back the decode share:** measure it on the anchor stacks, cite it, or both.
7. **Whether ONNX Runtime is a target in the paper.**
8. **Whether TS's profiles use production attention kernels.** They would reduce the bias, but they do not work with
   TS's quantized caches today.
9. **The configuration space:** weight precisions beyond FP16 and INT4, and whether separate key/value KV precisions go
   in the main text or the supplement.
10. **Whether heterogeneous compression (LRD, pruning) enters the surrogate.** Until then it is future work.
11. **The thresholds and budgets** for accuracy, ranking, transfer and selection, fixed before the first measurement.

---

## Writing rules for agents

- Map every claim to a figure, a table, a results file or a citation. Unknown numbers stay `\tbd{...}`.
- Terms:
  - "surrogate" for the cost model (keep "predictor" for code references);
  - "profiling" for the measurements that build a surrogate, since "calibration" means quantization calibration;
  - "data engine" for TS's role;
  - "anchor set" for configurations deployed through both TS and a vendor stack;
  - "selection", never "search", for what RQ4 does.
- Say "latency and energy", and derive average power as p̄ = E/T. Units: ms, ms/token, mJ, mJ/token, W.
- Say "decode latency" and "decode energy" wherever the scope matters; never imply time to first token or end-to-end
  latency.
- Scope every result: "for artifacts produced by pipeline X on device Y".
- Frame for mobile: battery, thermal limits, heterogeneous SoCs. Avoid serving vocabulary (throughput, batching)
  except when citing.
- Define E0–E5 once, in one table, and refer to them by name.
- Keep sentences short. Write no "novel", and no "significantly" without a statistical test.
- Figures: vector PDF, generated by scripts from the results files, never edited by hand; colorblind-safe palettes;
  only the axes or major grid lines; fonts legible at column width.
- Before stating what a related work lacks, read the full paper, not its abstract.
- Never commit the design PDF. Commit or push only when the user asks.

Proposed layout, created as needed:

```
paper/
  AGENTS.md      this guide
  main.tex       IEEEtran, compsoc journal option
  sections/      one .tex file per section
  figures/       generated PDFs; their scripts in figures/src/
  tables/        generated .tex tables
  refs.bib
  supplement/    supplemental material, built as a separate PDF
```

---

## Reading list

Opened during the 2026-12-13 search (only the abstracts were read, plus The Price of Precision's setup):
- [The Price of Precision: A Calibrated Cost Model for Mixed-Precision LLM Serving](https://arxiv.org/abs/2610.15629)
- [Context-Aware Precision Scheduling for Small Language Models](https://arxiv.org/abs/2610.15640)
- [Transferable Latency Prediction for Fast LLM Screening on Heterogeneous Edge Devices](https://arxiv.org/abs/2607.21602)
- [APreQEL: Adaptive Mixed Precision Quantization For Edge LLMs](https://arxiv.org/abs/2603.23575)
- [Hydra: Phase-Aware Workload Characterization of LLM Inference across Edge SoC Generations, Backends, and Quantization Levels](https://arxiv.org/abs/2608.25053)
- [MAPLE-Edge: A Runtime Latency Predictor for Edge Devices](https://arxiv.org/pdf/2204.12950)
- [LitePred (USENIX NSDI '24)](https://www.usenix.org/system/files/nsdi24-feng-chengquan.pdf)
- [Li, Paolieri and Golubchik: CNN inference-latency prediction across TFLite and PyTorch Mobile](https://qed.usc.edu/papers/li2024inference.pdf)
- [LLM-PQ](https://arxiv.org/pdf/2403.01136)
- [Sustainable LLM Inference for Edge AI](https://arxiv.org/pdf/2504.03360) (energy measured with Ollama)

Find and read before citing: HAQ, HAWQ-V3, nn-Meter, BRP-NAS, HELP, LLM-Viewer, LLMCompass, EdgeProfiler, PalmBench,
AMQ, MoFQ, NVIDIA ModelOpt AutoQuantize, Vidur, and a source for decode's share of on-device generation if it is cited
rather than measured.
