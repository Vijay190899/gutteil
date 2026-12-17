# Glossary (Deutsch – English)

Terms used in this repository and in German quality and production practice.

| Deutsch | English | Meaning here |
|---|---|---|
| **Gutteil** | good part | A part that meets specification; the accept verdict. |
| **Ausschuss** | scrap, reject | A part that is rejected; the reject verdict. |
| **Pseudoausschuss** | false reject | A good part rejected by the inspection. Its rate is the false-reject rate (FRR) the plant budgets with α. |
| **Schlupf** | escape, slip | A defective part that passes inspection and reaches the next process or the customer. Its rate is the escape rate. |
| **Nacharbeit** | rework | A rejected part that is repaired instead of scrapped. |
| **Prüfplatz**, **Prüfstation** | inspection station | One camera, light and computer at one point of the line. |
| **Sichtprüfung** | visual inspection | Inspection by eye or camera. |
| **Bildverarbeitung** | machine vision | Industrial image processing. |
| **Taktzeit** | cycle time | Time per part at a station; the latency budget. |
| **Losgröße** | batch (lot) size | Parts produced per changeover; small lots mean frequent variant changes. |
| **Variante**, **Typ** | product variant | One VisA category plays the role of one variant. |
| **Typwechsel**, **Rüsten** | changeover | Switching the line to another variant; needs the right model and threshold. |
| **Schwellwert** | threshold | τ: reject when the anomaly score is above it. |
| **Kalibrierung** | calibration | Here: setting τ from held-out good parts (split conformal). |
| **Fehlerart**, **Fehlerbild** | defect type, defect appearance | Scratch, crack, missing part, colour spot, … |
| **Grenzmuster** | limit sample | A physical reference part at the edge of acceptability, used to agree on what is still good. |
| **SPS** (speicherprogrammierbare Steuerung) | PLC | The line controller that reads the verdict and diverts rejected parts. |
| **MES** | manufacturing execution system | Records production and quality data per part. |
| **Rückverfolgbarkeit** | traceability | Which station, model version and threshold judged a given part. |
| **Reklamation** | customer complaint | What an escape costs; often followed by an 8D report. |
| **Werker** | line operator | Confirms or overrules flagged parts in the review UI. |
| **Qualitätssicherung (QS)** | quality assurance | The function that sets α and approves rollouts. |
| **Leiterplatte** | printed circuit board (PCB) | Four of the twelve VisA categories. |
| **Bestückung** | component placement | PCB assembly; misplaced or missing parts are structural defects. |
| **Beleuchtung** | lighting | The usual cause of drift at a camera station. |
| **Drift** | drift | Good parts start to look different from the calibration images. |
| **Mittelstand** | small and mid-sized companies | The intended users: plants without an in-house ML team. |
