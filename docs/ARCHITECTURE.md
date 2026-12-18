# Architecture

This document describes the **full target system** and marks, for every part, whether it is
**built** (code in this repository, tested, used by a recorded experiment) or **planned**
(designed in a Proposed ADR, not yet built). Today's code is the model, the calibration and
decision layer, evaluation, tracking, the ONNX/INT8 export path, the model package, the C++
inference runner and the capture tool for own parts; the station agent, its protocols and the
fleet are planned.

Legend used in the diagrams: **[built]** exists now · **[planned]** designed, not built.

## 1. System context (C4 level 1)

```mermaid
C4Context
  title Gutteil: system context
  Person(operator, "Line operator", "Confirms or overrules flagged parts")
  Person(qe, "Quality engineer", "Sets the reject budget alpha per variant, approves rollouts")
  System(gutteil, "Gutteil inspection system", "Judges every part at line speed and keeps the false-reject rate at or below alpha")
  System_Ext(camera, "Camera and trigger", "One image per part")
  System_Ext(plc, "PLC", "Diverts rejected parts, reads verdicts within the cycle")
  System_Ext(mes, "MES", "Per-part traceability record")
  System_Ext(gpu, "Training compute", "Kaggle 2 x T4 or a rented GPU")
  Rel(camera, gutteil, "image per part")
  Rel(gutteil, plc, "verdict", "OPC UA")
  Rel(gutteil, mes, "verdict, score, model version", "MQTT")
  Rel(operator, gutteil, "reviews flagged parts", "web UI")
  Rel(qe, gutteil, "alpha, approvals")
  Rel(gutteil, gpu, "distillation jobs", "DDP")
  UpdateLayoutConfig($c4ShapeInRow="4", $c4BoundaryInRow="1")
```

Status: the whole context is **planned** as a running system; the decision logic at its core
(score → calibrated threshold → verdict) is **built** and measured offline on VisA.

## 2. Containers (C4 level 2)

```mermaid
C4Container
  title Gutteil: containers
  Person(operator, "Line operator")
  System_Ext(camera, "Camera and trigger")
  System_Ext(plc, "PLC / MES")

  Container_Boundary(station, "Edge station, one per inspection point (three simulated on k3s)") {
    Container(runner, "Inference runner", "C++17, ONNX Runtime / TensorRT / OpenVINO", "[built: C++ runner on ONNX Runtime CPU, model package] [planned: TensorRT, OpenVINO, gRPC]")
    Container(agent, "Station agent", "Python", "[planned] threshold record, decision [built], OPC UA, MQTT, OTA client, drift statistics")
    ContainerDb(buffer, "Local buffer", "SQLite", "[planned] verdicts while offline")
  }

  Container_Boundary(central, "Central services on k3s") {
    Container(review, "Review queue and operator UI", "FastAPI + web UI", "[planned] uncertain parts plus a 2 percent random sample")
    Container(drift, "Drift monitor", "Python", "[planned] score and embedding shift, triggers recalibration")
    Container(registry, "Tracking and model registry", "MLflow", "[built: local SQLite tracking] [planned: registry, aliases]")
    Container(pipeline, "Training and release pipeline", "Dagster or Prefect, PyTorch DDP", "[planned] distil, export, INT8, evaluation gate")
    ContainerDb(datasets, "Dataset store", "DVC on object storage", "[planned] versioned images, labels, dataset cards")
    Container(obs, "Monitoring", "Prometheus and Grafana", "[planned] latency, reject rate, drift score per station")
    ContainerDb(broker, "Message broker", "MQTT (Mosquitto)", "[planned] verdicts and station state")
  }

  Rel(camera, runner, "frame")
  Rel(runner, agent, "score, heatmap", "gRPC")
  Rel(agent, plc, "verdict", "OPC UA")
  Rel(agent, broker, "verdict JSON", "MQTT")
  Rel(agent, buffer, "queue when offline")
  Rel(broker, review, "flagged parts")
  Rel(operator, review, "confirm or overrule")
  Rel(review, datasets, "labels")
  Rel(broker, drift, "scores, embeddings")
  Rel(drift, pipeline, "recalibrate or retrain")
  Rel(datasets, pipeline, "training data")
  Rel(pipeline, registry, "register model and threshold")
  Rel(agent, registry, "pull approved versions", "HTTPS")
  Rel(agent, obs, "metrics", "Prometheus")
  UpdateLayoutConfig($c4ShapeInRow="4", $c4BoundaryInRow="1")
```

## 3. Components built so far (C4 level 3, `src/gutteil/`)

```mermaid
flowchart LR
  subgraph data["gutteil.data [built]"]
    dl["download<br/>SHA-256, safe extract"]
    visa["visa<br/>split CSV, image and mask loading"]
    con["contracts<br/>labels, shapes, leakage"]
    spl["splits<br/>seeded fit / calibration / test"]
  end
  subgraph model["model [built]"]
    feat["features<br/>WRN-50 layer2+3, 3x3 aggregation"]
    pc["patchcore<br/>greedy coreset, kNN, smoothed map"]
  end
  subgraph decide["decision layer [built]"]
    cal["calibration<br/>split conformal, PAC option"]
    dec["decision<br/>traceable verdict"]
  end
  subgraph evalg["evaluation [built]"]
    met["metrics<br/>FRR, escape, AUROC, AU-PRO"]
    boot["bootstrap<br/>cluster CIs"]
    ev["evaluate + runner<br/>per category and seed"]
    fig["figures<br/>failure PNGs, results SVG"]
  end
  subgraph ops["tracking and export [built]"]
    trk["tracking<br/>MLflow, results JSON, provenance"]
    edge["edge<br/>ONNX, latency, static INT8"]
    log["logs + errors<br/>JSON logs, error taxonomy"]
  end
  subgraph station["station side [built]"]
    pkg["package + package_build<br/>manifest, thresholds per precision, checksums"]
    cpp["edge/cpp gutteil-runner<br/>C++17, ONNX Runtime, Pillow-exact resize"]
    cap["capture + owndata<br/>own parts, quality band, contract, split"]
  end
  cli["cli: data, exp001-008, figures, package, judge, capture, own-split"]

  dl --> visa --> con --> spl --> ev
  feat --> pc --> ev
  ev --> cal --> dec
  ev --> met --> boot
  ev --> fig
  ev --> trk
  pc --> edge
  cal --> edge
  cli --> dl
  cli --> ev
  cli --> edge
  cli --> fig
  edge --> pkg
  cal --> pkg
  pkg --> cpp
  cli --> pkg
  cli --> cap
  cap -.->|own-part data set| spl
```

A **model package** ([ADR-0018](adr/0018-model-package-format.md)) is what leaves the
training side: the ONNX graph(s), the preprocessing spec, τ per α and precision (calibrated
through the package's own preprocessing), provenance and SHA-256 checksums. The C++ runner
([ADR-0019](adr/0019-cpp-runner-implementation.md)) and the Python reference (`gutteil judge`)
both execute it and print the same JSON line per part; CI holds them to the same scores. The
capture tool ([ADR-0020](adr/0020-own-part-capture-and-split.md)) produces the own-part data
set that stage 3 needs.

The model proposes, code decides: `PatchCoreModel` returns a score and a map;
`calibration.split_conformal_threshold` turns held-out good scores into τ; `decision.decide`
compares and returns a `Verdict` with part id, score, τ, α, calibration size and model version.

## 4. Data flow

```mermaid
flowchart TB
  subgraph offline["Offline evaluation and release [built up to the ONNX/INT8 files]"]
    A["VisA archive + split CSV<br/>SHA-256 verified"] --> B["contracts"]
    B --> C["fit images"] --> D["backbone embeddings<br/>float16"] --> E["greedy coreset<br/>memory bank"]
    B --> F["calibration images"] --> G["scores"] --> H["conformal threshold tau"]
    B --> I["test images"] --> J["scores + maps"] --> K["FRR, escape, AUROC, AU-PRO<br/>cluster bootstrap"]
    H --> K
    K --> L["results JSON + MLflow"]
    E --> M["ONNX graph<br/>bank as constant"] --> N["INT8 QDQ<br/>calibrated on fit images"]
  end
  subgraph online["On the line [runner built; agent, PLC and broker planned]"]
    P["camera frame"] --> Q["runner: score + map [built]"] --> R["agent: score > tau ?"]
    R --> S["verdict to PLC (OPC UA)"]
    R --> T["verdict to MES and broker (MQTT)"]
    T --> U["review queue<br/>uncertain + 2 % random"]
    T --> V["drift monitor"]
  end
  subgraph feedback["Feedback [planned]"]
    U --> W["labels in DVC"] --> X["retrain / distil (DDP)"] --> Y["export + INT8 + evaluation gate"] --> Z["registry"]
    V --> RC["recalibrate on fresh good parts"] --> Z
    Z --> OTA["OTA: shadow, canary, fleet"] --> Q
  end
  N --> PK["model package<br/>manifest + tau per precision [built]"]
  PK -.->|release artefact| Z
```

Two loops keep the model honest. The **fast loop** reacts to drift (a new lamp): it reruns
conformal calibration on fresh, operator-confirmed good parts and ships a new threshold in
minutes, without retraining. The **slow loop** turns operator decisions into labels, retrains,
quantises and rolls out through shadow and canary stations.

## 5. Key flows (sequence diagrams)

### 5.1 Inspect a part [planned; decision step built]

```mermaid
sequenceDiagram
  autonumber
  participant Cam as Camera
  participant Run as Runner (C++)
  participant Ag as Station agent
  participant PLC as PLC
  participant MQ as MQTT broker
  participant Rev as Review queue
  Cam->>Run: trigger + frame (part id 48213)
  Run->>Run: resize to 256x256, ONNX inference
  Run->>Ag: score, heatmap (gRPC)
  Ag->>Ag: decide(score, tau, alpha, model version) [built]
  Ag->>PLC: Verdict = Ausschuss, PartId = 48213 (OPC UA)
  PLC-->>Ag: handshake bit
  Ag->>MQ: verdict JSON + heatmap ref (QoS 1)
  alt score near tau or 2 % random sample
    MQ->>Rev: queue part for operator review
  end
  Note over Ag: offline: verdicts buffered in SQLite and replayed in order
```

### 5.2 Drift → recalibrate → roll out [planned]

```mermaid
sequenceDiagram
  autonumber
  participant Ag as Station agent
  participant Dm as Drift monitor
  participant Op as Operator
  participant Cal as Calibration job
  participant Reg as Registry
  participant St as Stations
  Ag->>Dm: window of scores + pooled embeddings
  Dm->>Dm: exceedance rate vs binomial bound, embedding distance vs calibration
  Dm-->>Op: alarm: good-part scores shifted (new lamp?)
  Op->>Cal: confirm n >= 100 fresh good parts
  Cal->>Cal: score with current model, split_conformal_threshold(alpha) [built]
  Cal->>Reg: register threshold record v+1 (same model)
  Reg->>St: shadow: new tau evaluated, old tau decides
  St-->>Reg: shadow reject rate within bound
  Reg->>St: canary station, then fleet
  alt reject rate spikes on canary
    St->>St: automatic rollback to previous threshold
  end
```

### 5.3 Label → retrain → promote [planned]

```mermaid
sequenceDiagram
  autonumber
  participant Op as Operator UI
  participant D as DVC dataset
  participant P as Pipeline (Dagster)
  participant G as GPUs (DDP)
  participant R as MLflow registry
  participant S as Stations
  Op->>D: confirmed labels (good / defect type)
  D->>P: new dataset version
  P->>G: distil DINOv2 teacher into student (DDP, 2 x T4)
  G-->>P: checkpoint
  P->>P: export ONNX, INT8 PTQ, calibrate tau per precision
  P->>P: evaluation gate: FRR <= alpha, escape not worse than champion, INT8 parity
  P->>R: register challenger
  R->>S: shadow on all stations
  S-->>R: shadow report
  R->>R: promote challenger to champion (alias)
  R->>S: canary, then fleet, rollback on reject spike
```

## 6. Deployment

```mermaid
flowchart LR
  subgraph dev["Development laptop [built]"]
    mac["Apple M5, 16 GB<br/>PyTorch MPS, ONNX Runtime CPU<br/>MLflow SQLite"]
  end
  subgraph ci["GitHub Actions [built]"]
    gha["ubuntu-latest<br/>lint, mypy, tests, CPU torch"]
  end
  subgraph train["Training [planned]"]
    kag["Kaggle 2 x T4<br/>PyTorch DDP"]
  end
  subgraph cluster["k3s cluster [planned]"]
    direction TB
    svc["MLflow registry, review UI,<br/>drift monitor, Mosquitto,<br/>Prometheus, Grafana"]
    s1["station-1 pod"]
    s2["station-2 pod"]
    s3["station-3 pod"]
  end
  subgraph edgehw["Physical station [planned, optional]"]
    hw["Raspberry Pi 5 or Jetson Orin Nano<br/>USB camera + lamp"]
  end
  mac -->|git push| gha
  mac -->|jobs| kag
  kag -->|models| svc
  svc -->|OTA| s1
  svc -->|OTA| s2
  svc -->|OTA| s3
  svc -->|OTA| hw
```

The fleet is simulated: three station containers on one k3s cluster run the same agent and
runner against recorded image streams, so shadow, canary and rollback logic is real even with
one physical camera.

## 7. Cross-cutting concerns

| Concern | Today [built] | Target [planned] |
|---|---|---|
| Provenance | Results JSON with git SHA (captured at start), data fingerprint, seeds, hardware, command; MLflow tags | Same, plus model version and calibration id in every verdict |
| Errors | Typed errors with stable codes (`gutteil.errors`) | Same codes exported as Prometheus counters |
| Logging | JSON lines with `run_id` (`gutteil.logs`) | Shipped to a central store per station |
| Contracts | Data contracts at ingest (VisA and own captures); export parity check; package manifest validated and checksummed by both runners | Camera frame contract at the station, gRPC schema |
| Security | Untrusted archive extracted with the tar `data` filter | OPC UA certificates, MQTT TLS, signed OTA artefacts |
| Licences | MIT code; VisA CC BY 4.0; WRN-50 weights carry ImageNet terms | Distilled student with Apache-2.0 teacher ([ADR-0014](adr/0014-dinov2-distillation-ddp.md)) |

## 8. Decisions

All decisions are in the [ADR index](adr/README.md). The ones that shape this document:
[0002](adr/0002-decision-at-a-fixed-reject-budget.md) (decision at a fixed budget),
[0005](adr/0005-split-conformal-threshold.md) (conformal threshold),
[0009](adr/0009-onnx-interchange-format.md) (ONNX),
[0011](adr/0011-cpp-edge-runner.md) (C++ runner),
[0012](adr/0012-opc-ua-and-mqtt.md) (OPC UA and MQTT),
[0013](adr/0013-ota-rollout-policy.md) (OTA rollout),
[0015](adr/0015-drift-detection.md) (drift).
