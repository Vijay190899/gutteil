# Risk register

Likelihood and impact: L (low), M (medium), H (high). Owner: the maintainer (Vijay) unless
stated. Reviewed at every stage gate.

| # | Risk | Likelihood | Impact | Mitigation | Status |
|---|---|---|---|---|---|
| R1 | **The project reads as a generic anomaly-detection exercise.** PatchCore on a benchmark is a common student project. | H | H | Lead with the decision layer (FRR guarantee, escape rate), edge export, OPC UA and the fleet loop; AUROC tables stay in the appendix ([ADR-0002](adr/0002-decision-at-a-fixed-reject-budget.md)). | Mitigated in README structure |
| R2 | **Exchangeability fails between calibration and test good images**, so FRR exceeds α even without drift. | M | H | Measure achieved FRR per category against α with intervals (EXP-001); if it fails, report it and test with a held-out slice of test-good images as a diagnostic, never as calibration for reported numbers. | Measured in EXP-001 |
| R3 | **Per-category FRR at α = 1 % cannot be measured precisely** with 50–100 good test images. | H | M | Pool across categories and seeds with stratified cluster bootstrap; state n; use simulation to show the guarantee itself ([EVAL_PROTOCOL](EVAL_PROTOCOL.md)). | Accepted, documented |
| R4 | **"Onboard from 30 images at 1 % FRR" is impossible** with split conformal. | certain | M | Corrected promise in [PLAN](PLAN.md); minimum n per α in [ADR-0005](adr/0005-split-conformal-threshold.md). | Closed ([FAIL-003](failures/FAIL-003-alpha-1pct-infeasible-with-80-20.md)) |
| R5 | **Memory and time on a shared 16 GB laptop.** Another heavy job runs in parallel. | M | M | float16 embeddings, per-category processing, chunked projection, 1,024-row kNN chunks, resumable per-category checkpoints; peak RSS logged per run. | Mitigated |
| R6 | **The memory bank makes ONNX files and CPU latency large** (10 % coreset ≈ 300 MB). | H | M | Measure the 1 % bank as the edge setting (EXP-002); distil a student without a bank ([ADR-0014](adr/0014-dinov2-distillation-ddp.md)); option to move kNN out of the graph ([ADR-0009](adr/0009-onnx-interchange-format.md)). | Measured in EXP-002 |
| R7 | **INT8 breaks the score scale** and the FP32 threshold no longer holds. | H | H | Recalibrate τ per precision; compare at equal α; keep distances in FP32 if needed ([ADR-0010](adr/0010-int8-ptq-before-qat.md)). | Measured in EXP-002 |
| R8 | **Laptop numbers are mistaken for edge numbers.** | M | H | Every latency table says "laptop, not edge hardware"; TensorRT/Jetson/Pi marked "not yet run". | Mitigated |
| R9 | **Legacy ONNX exporter removed upstream** (TorchScript-based, deprecated since PyTorch 2.9). | M | M | uv.lock pins torch; migrate to the `torch.export` exporter in stage 2 with the parity test as the gate. | Open |
| R10 | **Backbone licence.** WRN-50 ImageNet weights inherit ImageNet's non-commercial terms. | certain | M | Stated in NOTICE; the stage-1 student uses an Apache-2.0 teacher ([ADR-0014](adr/0014-dinov2-distillation-ddp.md)). | Documented |
| R11 | **The C++ runner adds scope** that pushes the station and fleet work out. | M | M | Cut line 1 in [PLAN](PLAN.md): keep Python + ONNX Runtime and say so. | Open |
| R12 | **MVTec AD 2 test labels are withheld** (scored only by MVTec's server). | H | L | Use own lighting-drift captures for the incident; MVTec AD 2 for robustness only. | Open |
| R13 | **No real PLC or MES** to integrate with. | H | M | Simulated OPC UA client and MQTT consumer in stage 3; protocol and information model documented ([ADR-0012](adr/0012-opc-ua-and-mqtt.md)). | Open |
| R14 | **Untrusted downloaded data.** | L | H | SHA-256 pinning; tar `data` filter; nothing from `data/` is executed; scripts kept outside it. | Mitigated |
