<p align="center">
  <img src="assets/banner.svg" alt="Gutteil: visuelle Prüfung an der Linie mit garantierter Pseudoausschussrate" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Vijay190899/gutteil/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Vijay190899/gutteil/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="Lizenz: MIT" src="https://img.shields.io/badge/Lizenz-MIT-2DD4BF"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-38BDF8">
  <img alt="Status: öffentlich im Aufbau" src="https://img.shields.io/badge/Status-öffentlich%20im%20Aufbau-F08A34">
  <img alt="Stufe 1 von 5: kalibrierte Entscheidungen" src="https://img.shields.io/badge/Stufe-1%20von%205%20·%20kalibrierte%20Entscheidungen-1C2B3D">
  <img alt="Daten: VisA, CC BY 4.0" src="https://img.shields.io/badge/Daten-VisA%20·%20CC%20BY%204.0-3B4D63">
  <img alt="Edge: ONNX, INT8" src="https://img.shields.io/badge/Edge-ONNX%20·%20INT8-3B4D63">
  <a href="https://github.com/Vijay190899/gutteil/commits/main"><img alt="Letzter Commit" src="https://img.shields.io/github/last-commit/Vijay190899/gutteil"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>Deutsch</b>
</p>

**Gutteil** ist ein Prüfplatz für die Fertigungslinie: ein Kamerabild pro Teil, eine
Entscheidung Gutteil oder Ausschuss im Takt der Linie auf günstiger Hardware, und eine
Pseudoausschussrate, die das Werk vorgibt und das System garantiert. Ein Anomaliemodell, das nur
Gutteile gesehen hat, liefert einen Score; über das Teil entscheidet ein Schwellwert, der auf
zurückgehaltenen Gutteilen kalibriert ist.

Die Werkleitung sagt: *„Höchstens 1 % Pseudoausschuss."* Wie viele Bilder von Gutteilen muss man
zurückhalten, um das zu garantieren? **Genau 99.** Split-konforme Kalibrierung sichert eine
Pseudoausschussrate α nur mit n ≥ 1/α − 1 zurückgehaltenen Gutteilbildern zu; mit den 30 Bildern,
die Anbieter gern nennen, lassen sich bestenfalls 1/31 ≈ 3,2 % garantieren.

<p align="center"><img src="assets/calibration-size.svg" alt="Eine Garantie von 1 % Pseudoausschuss braucht mindestens 99 gute Kalibrierbilder; mit 30 sind bestenfalls 3,2 % garantierbar" width="100%"></p>

> [!NOTE]
> **Öffentlich im Aufbau.** Stufe 0 ist abgeschlossen, die Kalibrierhälfte von Stufe 1 ist
> gemessen ([EXP-001](docs/experiments/EXP-001-patchcore-visa-conformal.md)). Auf allen 12
> VisA-Kategorien mit drei Seeds hält ein split-konformer Schwellwert die gepoolte
> Pseudoausschussrate bei **1,2 % [0,7; 1,7]** für ein Budget von 1 % und bei **5,1 % [3,8; 6,5]**
> für 5 %. Der Preis ist der Schlupf: **46 %** bzw. **27 %** der fehlerhaften Teile kommen durch.
> Wird nur der Bereich des Teils bewertet, sinkt der Schlupf um 1,8 bzw. 2,1 Punkte; das ist jetzt
> der Standard ([EXP-004](docs/experiments/EXP-004-part-region-roi.md)). Pro Kategorie besteht das
> Budget von 5 % die Prüfung in allen 12 Kategorien; das Budget von 1 % scheitert an pcb1, wo
> Haare und Fasern neben der Platine bewertet werden
> ([EXP-005](docs/experiments/EXP-005-gate-verdicts-pcb1.md)). Die Bild-AUROC liegt bei **92,0**
> (92,3 mit Teilbereich), gegenüber 92,4 für PatchCore im VisA-Paper. Der gesamte Bewertungspfad
> läuft als ein ONNX-Graph; auf der Laptop-CPU braucht er 34 ms pro Teil in FP32 und 28 ms mit
> INT8-Faltungen bei unveränderter Bild-AUROC
> ([EXP-002](docs/experiments/EXP-002-onnx-latency-int8.md)); Edge-Geräte sind noch nicht
> gemessen. Prüfplatz-Agent, OPC UA und Flotten-Rollout sind geplant, nicht gebaut; C++-Runner und
> destilliertes Student-Modell sind in Arbeit. Jede Zahl stammt aus einer eingecheckten
> Ergebnisdatei mit Codeversion, Datenversion, Hardware und Seed. Das
> [Build-Log](docs/BUILD_LOG.md) dokumentiert den Fortschritt, jede Entscheidung ist ein
> [ADR](docs/adr/README.md).

## Warum

- **Eine Linie braucht eine Entscheidung, keine Rangfolge.** Veröffentlichungen zur
  Anomalieerkennung berichten AUROC; ein Prüfplatz muss jedes Teil annehmen oder ausschleusen.
  Die Werkleitung fragt: „Wie viele Gutteile werft ihr weg, und wie viele Fehler rutschen durch?"
  Gutteil berichtet genau das: die Pseudoausschussrate beim vom Werk gesetzten Budget α und den
  Schlupf, den dieses Budget kostet, jeweils mit Konfidenzintervallen.
- **Die Pseudoausschussrate ist garantiert, nicht eingestellt.** Ein split-konformer
  Schwellwert auf n zurückgehaltenen Gutteilbildern hält die erwartete Pseudoausschussrate bei
  höchstens α, für jedes Modell und jede Score-Verteilung, solange neue Gutteile so aussehen wie
  die Kalibrierbilder. Wechselt die Beleuchtung, dauert die Neukalibrierung Minuten, ohne
  Nachtraining.
- **Eine Auswertung, die man prüfen kann.** Fit-, Kalibrier- und Testbilder sind per Code
  getrennt; jede Zahl stammt aus einer eingecheckten Ergebnisdatei mit Commit,
  Datenfingerabdruck, Seeds, Hardware und Befehl; Intervalle kommen aus einem Cluster-Bootstrap
  über Testbilder; die schlechtesten Kategorien stehen oben.
- **Die offene Frage.** Wie niedrig darf das Budget werden, bevor der Schlupf unbrauchbar wird,
  und wie viel davon übersteht INT8 auf Hardware für 100–250 € und einen Beleuchtungswechsel?
  Gutteil misst es und berichtet das Ergebnis, wie es auch ausfällt.

## Was enthalten ist

| Teil | Name | Was es ist | Stand |
|---|---|---|---|
| Daten | `gutteil.data` | VisA-Download mit SHA-256-Prüfung, sicheres Entpacken, Datenverträge (Labels, Masken, Formate), Fit/Kalibrier/Test-Aufteilung mit Seeds und Leakage-Prüfung | Gebaut ([DATA_CARD](docs/DATA_CARD.md), [ADR-0006](docs/adr/0006-split-protocol.md)) |
| Modell | `gutteil.patchcore`, `gutteil.roi` | PatchCore nach dem Paper selbst implementiert: WideResNet-50 Layer 2+3, Greedy-Coreset auf Zufallsprojektion, Nächster-Nachbar-Score, geglättete Anomaliekarten; Teilbereich aus den guten Fit-Bildern geschätzt und im Graphen gespeichert | Gebaut und gemessen ([ADR-0004](docs/adr/0004-own-patchcore-implementation.md), [ADR-0021](docs/adr/0021-part-region-roi-in-the-graph.md), [EXP-001](docs/experiments/EXP-001-patchcore-visa-conformal.md), [EXP-004](docs/experiments/EXP-004-part-region-roi.md)) |
| Entscheidung | `gutteil.calibration`, `gutteil.decision`, `gutteil.gate` | Split-konformer Schwellwert mit Garantie für endliche Stichproben (plus kalibrierbedingte Variante); rückverfolgbares Urteil pro Teil; Prüfung pro Kategorie mit exaktem Austauschbarkeitstest | Gebaut, per Simulation getestet, gemessen ([ADR-0005](docs/adr/0005-split-conformal-threshold.md), [EXP-005](docs/experiments/EXP-005-gate-verdicts-pcb1.md)) |
| Auswertung | `gutteil.metrics`, `gutteil.bootstrap` | Pseudoausschuss und Schlupf, Bild- und Pixel-AUROC, Pixel-AP, exaktes AU-PRO, Cluster-Bootstrap | Gebaut ([EVAL_PROTOCOL](docs/EVAL_PROTOCOL.md)) |
| Edge-Export | `gutteil.edge` | Gesamter Bewertungspfad als ein ONNX-Graph, Latenz bei Batch 1, statisches INT8, kalibriert auf Gutteilen | Laptop-Benchmark erledigt ([EXP-002](docs/experiments/EXP-002-onnx-latency-int8.md)): 28 ms pro Teil auf der CPU mit INT8-Faltungen; TensorRT, OpenVINO, Jetson und Pi noch nicht gelaufen |
| Prüfplatz | Runner (C++), Agent, OPC UA, MQTT, Review-Oberfläche | Urteil pro Teil an SPS und MES, mit Modellversion | Modellpaket und C++-Runner gebaut ([ADR-0018](docs/adr/0018-model-package-format.md), [ADR-0019](docs/adr/0019-cpp-runner-implementation.md)); Agent, OPC UA, MQTT und Review-Oberfläche geplant ([ADR-0012](docs/adr/0012-opc-ua-and-mqtt.md)) |
| Flotte | Registry, OTA, Driftmonitor, k3s | Shadow → Canary → Flotte mit Rollback; Neukalibrierung bei Drift | Geplant ([ADR-0013](docs/adr/0013-ota-rollout-policy.md), [ADR-0015](docs/adr/0015-drift-detection.md)) |
| Student-Modell | DINOv2 → kleines CNN, DDP | Schnelleres, permissiv lizenziertes Modell für den Prüfplatz | In Arbeit ([ADR-0016](docs/adr/0016-student-architecture.md), [ADR-0017](docs/adr/0017-student-anomaly-score.md), [EXP-009](docs/experiments/EXP-009-distilled-student-mps.md)) |

## Wie es funktioniert

```mermaid
flowchart LR
    subgraph Fit["Nur Gutteile"]
        F[Fit-Bilder] --> B[WRN-50 Patch-Merkmale] --> C[Greedy-Coreset<br/>Memory Bank]
        F --> R[Teilbereich]
        K[Kalibrierbilder<br/>nie in der Bank] --> S1[Scores] --> T["Konformer Schwellwert τ<br/>k = ⌈(n+1)(1−α)⌉"]
    end
    subgraph Line["Jedes Teil an der Linie"]
        I[Kamerabild] --> M[Score = größte<br/>Nächster-Nachbar-Distanz<br/>im Teilbereich]
        M --> D{"Score > τ ?"}
        D -- nein --> G[Gutteil]
        D -- ja --> A[Ausschuss<br/>+ Heatmap]
    end
    C --> M
    R --> M
    T --> D
```

Die Memory Bank speichert Patch-Merkmale von Gutteilen. Der Score eines neuen Teils ist der
Abstand seines auffälligsten Patches zum nächsten guten Patch; gezählt werden nur Patches im
Teilbereich, der aus denselben Gutteilbildern geschätzt wird (ein Fussel neben dem Teil kann es
nicht ausschleusen). Der Schwellwert τ ist der k-t
kleinste Score unter n Gutteilbildern, die die Bank nie gesehen hat; mit k = ⌈(n + 1)(1 − α)⌉
wird ein neues Gutteil mit Wahrscheinlichkeit höchstens α ausgeschleust. Die Entscheidung sind
zehn Zeilen getesteter Code außerhalb des Modells; ein gedrifteter Prüfplatz lässt sich daher
neu kalibrieren, ohne Nachtraining und ohne neuen Export.

Details: [Architektur](docs/ARCHITECTURE.md) · [Auswertungsprotokoll](docs/EVAL_PROTOCOL.md) ·
[Datenkarte](docs/DATA_CARD.md) · [Modellkarte](docs/MODEL_CARD.md) · [ADRs](docs/adr/README.md)
(Dokumentation auf Englisch)

## Fahrplan

| Stufe | Ziel | Kriterium zum Weitergehen | Stand |
|---|---|---|---|
| 0 · Belastbare Baseline | VisA mit Fingerabdrücken und Datenverträgen, eigenes PatchCore, Auswertung mit Intervallen | Literaturmetriken im veröffentlichten Bereich, oder die Abweichung erklärt | ✅ erledigt: Bild-AUROC 92,0 gegenüber 92,4 veröffentlicht, Pixel-AUROC 98,4 gegenüber 98,4 |
| 1 · Kalibrierte Entscheidungen | Konforme Schwellwerte; DINOv2 → CNN-Student mit DDP | Pseudoausschuss ≤ α auf zurückgehaltenen Gutteilen in jeder Kategorie | 🔄 Prüfung bei α = 5 % in 12 von 12 Kategorien bestanden, bei α = 1 % in 11 von 12 (pcb1: Schmutz neben der Platine); Destillation in Arbeit |
| 2 · Edge-Export | ONNX, INT8 (PTQ, bei Bedarf QAT), TensorRT, OpenVINO, C++-Runner | INT8 verliert ≤ 1 Punkt AUROC und hält Pseudoausschuss ≤ α; Latenz passt zu einer genannten Taktzeit | 🔄 ONNX + INT8 auf dem Laptop gemessen (+0,2 Punkte AUROC, 1,19-mal schneller); noch keine Gerätezahlen |
| 3 · Prüfplatz | Agent, OPC UA und MQTT, Review-Oberfläche | Durchgängiges Demovideo mit eigenen Teilen | ⚪ |
| 4 · Flotten-MLOps | Registry, OTA mit Shadow und Canary, Driftmonitor, Nachtraining auf k3s | Ein aufgezeichneter Beleuchtungsdrift: erkannt, neu kalibriert, behoben | ⚪ |
| 5 · Optional | Logische Anomalien oder synthetische Fehler | Ergebnisse pro Klasse mit Intervallen | ⚪ |

Der vollständige Plan mit Zeitplan, Kürzungsreihenfolge und Budget steht in
[docs/PLAN.md](docs/PLAN.md).

## Ergebnisse

VisA, offizielle 1-Klassen-Testaufteilung, 12 Kategorien; PatchCore (WideResNet-50, Coreset
10 %, 256 × 256, ohne Zuschnitt) mit split-konformem Schwellwert. Drei Seeds der
Fit/Kalibrier-Aufteilung; 95-%-Intervalle aus einem Cluster-Bootstrap über Testbilder
(2.000 Wiederholungen). Code `44b03e9`, Datenfingerabdruck `d0e0cb68fd236138`, Apple-M5-Laptop
(MPS), 101 Minuten, maximal 4,7 GB Arbeitsspeicher. Quelle:
[`results/EXP-001.json`](results/EXP-001.json).

**Kernergebnis: Entscheidungsraten am kalibrierten Schwellwert** ([EXP-001](docs/experiments/EXP-001-patchcore-visa-conformal.md)):

| Budget α | Pseudoausschuss, gepoolt (n Gutteile) | Schlupf, gepoolt (n fehlerhaft) | Pseudoausschuss, Mittel der Kategorien | Schlupf, Mittel der Kategorien |
|---|---|---|---|---|
| 1 % | **1,2 %** [0,7; 1,7] (962) | **46,1 %** [44,1; 48,1] (1.200) | 1,1 % [0,6; 1,6] | 46,1 % [44,1; 48,1] |
| 5 % | **5,1 %** [3,8; 6,5] (962) | **26,7 %** [24,6; 28,7] (1.200) | 4,9 % [3,7; 6,3] | 26,7 % [24,6; 28,7] |

<p align="center"><img src="assets/results-exp001.svg" alt="Gepoolt über 12 VisA-Kategorien bleibt der Pseudoausschuss im Budget (1,2 % bei 1 %, 5,1 % bei 5 %), während 46 % bzw. 27 % der Fehler durchrutschen; pcb1 verletzt das Budget" width="100%"></p>

**Gepoolt hält die Garantie.** Beide gepoolten Intervalle enthalten das Budget; eine Simulation
über 20.000 synthetische Kalibrierziehungen bestätigt die Regel selbst
(`tests/test_calibration.py`). Bei α = 1 % ist der Schwellwert in jeder Kategorie der größte
Kalibrier-Score (k = n für n = 100–181). Ein einziges ungewöhnliches Gutteilbild legt ihn also
fest: Bei candle springt der Schlupf zwischen den Seeds von 32 % auf 69 %.

**Ein niedriges Budget bezahlt man mit Schlupf.** Um die durchrutschenden Fehler zu halbieren,
braucht es ein lockereres Budget oder ein besseres Modell, keinen klügeren Schwellwert. Wie die
Fehlentscheidungen aussehen, zeigt die
[Grafik der Fehlerfälle](docs/experiments/EXP-001-patchcore-visa-conformal.md#failure-slices). Die
schlechtesten Kategorien zuerst:

| Kategorie | n Fit / Kalibrierung / Test gut / fehlerhaft | Pseudoausschuss α = 1 % | Schlupf α = 1 % | Pseudoausschuss α = 5 % | Schlupf α = 5 % | Bild-AUROC |
|---|---|---|---|---|---|---|
| macaroni2 | 720 / 180 / 100 / 100 | 1 % [0; 2] | 98 % [96; 100] | 4 % [1; 8] | 86 % [79; 91] | 0,642 [0,569; 0,712] |
| macaroni1 | 720 / 180 / 100 / 100 | 0 % [0; 0] | 94 % [89; 98] | 2 % [0; 5] | 57 % [48; 66] | 0,903 [0,859; 0,941] |
| capsules | 433 / 109 / 60 / 100 | 2 % [0; 6] | 61 % [52; 70] | 5 % [0; 12] | 55 % [46; 64] | 0,750 [0,678; 0,816] |
| cashew | 350 / 100 / 50 / 100 | 0 % [0; 0] | 50 % [42; 59] | 1 % [0; 2] | 24 % [16; 32] | 0,976 [0,953; 0,992] |
| candle | 720 / 180 / 100 / 100 | 1 % [0; 3] | 48 % [40; 56] | 4 % [1; 8] | 17 % [10; 24] | 0,971 [0,950; 0,987] |
| pcb3 | 724 / 181 / 101 / 100 | 1 % [0; 2] | 46 % [37; 54] | 5 % [2; 10] | 24 % [16; 32] | 0,960 [0,935; 0,980] |
| pcb1 | 723 / 181 / 100 / 100 | **4 % [1; 6]** | 41 % [34; 48] | **10 % [5; 16]** | 8 % [4; 13] | 0,970 [0,949; 0,986] |
| pcb2 | 720 / 181 / 100 / 100 | 2 % [0; 5] | 39 % [31; 48] | 4 % [1; 8] | 19 % [13; 27] | 0,944 [0,912; 0,972] |
| fryum | 350 / 100 / 50 / 100 | 1 % [0; 2] | 36 % [27; 44] | 6 % [1; 13] | 23 % [15; 31] | 0,937 [0,901; 0,968] |
| pipe_fryum | 350 / 100 / 50 / 100 | 1 % [0; 2] | 24 % [19; 29] | 9 % [3; 17] | 2 % [0; 5] | 0,997 [0,992; 1,000] |
| pcb4 | 723 / 181 / 101 / 100 | 1 % [0; 3] | 11 % [6; 17] | 8 % [3; 13] | 2 % [0; 5] | 0,995 [0,988; 0,999] |
| chewinggum | 353 / 100 / 50 / 100 | 0 % [0; 0] | 5 % [2; 9] | 0 % [0; 0] | 4 % [1; 8] | 0,996 [0,989; 1,000] |

**Nur den Teilbereich zu bewerten hilft etwas und ist jetzt der Standard**
([EXP-004](docs/experiments/EXP-004-part-region-roi.md), [ADR-0021](docs/adr/0021-part-region-roi-in-the-graph.md)).
Der Bereich wird aus den guten Fit-Bildern geschätzt, nach einer Regel, die vor jedem
Testergebnis feststand; Patches außerhalb können den Score nicht bestimmen. Gepaart auf
denselben Memory Banks, 12 Kategorien × 3 Seeds:

| Budget α | Schlupf, Baseline → Teilbereich | Differenz (Punkte) | Pseudoausschuss mit Teilbereich |
|---|---|---|---|
| 1 % | 46,1 % → **44,4 %** | −1,8 [−2,2; −1,3] | 1,3 % [0,7; 1,9] |
| 5 % | 26,7 % → **24,5 %** | −2,1 [−2,8; −1,5] | 5,7 % [4,4; 7,1] |

Die Bild-AUROC steigt um 0,29 Punkte [0,06; 0,56], das AU-PRO um 2,0 Punkte. Der meiste Schlupf
bleibt: Er ist ein Problem der Merkmale (macaroni2 lässt bei α = 1 % weiter 98 % durch), nicht des
Hintergrunds.

**Pro Kategorie hält das Budget von 5 %; 1 % scheitert an pcb1, und die Ursache ist Schmutz,
nicht das Teil** ([EXP-005](docs/experiments/EXP-005-gate-verdicts-pcb1.md)). Die Prüfung, vor den
Ergebnissen im Code festgelegt, lässt eine Kategorie bestehen, wenn ihr Kalibrierset groß genug
ist und die guten Testteile keines Seeds der Austauschbarkeit widersprechen (exakter
Randtest, p ≥ 0,01). Auf der übernommenen Pipeline:

| Budget und Schwellwert | Pseudoausschuss, gepoolt | Schlupf, gepoolt | Bestandene Kategorien |
|---|---|---|---|
| 1 %, split-konform | 1,3 % [0,7; 1,9] | 44,4 % [42,4; 46,4] | 11 von 12 |
| 1 %, kalibrierbedingt (PAC, δ = 10 %) | — | — | keine: braucht 230 gute Kalibrierbilder, VisA hat höchstens 181 |
| 5 %, split-konform | 5,7 % [4,4; 7,1] | 24,5 % [22,7; 26,5] | 12 von 12 |
| 5 %, kalibrierbedingt (PAC, δ = 10 %) | **3,4 %** [2,3; 4,4] | 31,6 % [29,5; 33,6] | 12 von 12 |

pcb1 schleust bei α = 1 % auf zwei von drei Seeds 5 von 100 guten Platinen aus (p = 0,005). Acht
der zehn Fehlausschleusungen haben ihr Maximum auf Haaren, Fasern oder einem Schmierfleck neben
der Platine, innerhalb des Teilbereichs; Beleuchtung, Lage, Ausrichtung der Platine und
Aufnahmereihenfolge sind ausgeschlossen. Bei α = 1 % ist der Schwellwert der größte von 181
Kalibrier-Scores; ob er hält, hängt also davon ab, ob das schlimmste Schmutzteil in der
Kalibrierung oder im Test landet. Mit 50–101 guten Testbildern pro Kategorie erkennt die Prüfung
nur große Verletzungen: Bei α = 5 % meldet sie eine Kategorie mit tatsächlich 10 %
Pseudoausschuss auf einem Seed nur in 6–20 % der Fälle.

**Die Baseline reproduziert veröffentlichte PatchCore-Zahlen** (Mittel über die 12 Kategorien, %):

| Quelle | Bild-AUROC | Bild-AP | Pixel-AUROC | Pixel-AP | AU-PRO (30 % FPR) |
|---|---|---|---|---|---|
| **Dieses Repo, EXP-001** (WRN-50, Coreset 10 %, 256 px, ohne Zuschnitt, 3 Seeds) | **92,0** | **93,2** | **98,4** | **39,9** | **89,4** |
| VisA-Paper, Tabelle 6 (PatchCore, WRN-50) | 92,4 | 93,3 | 98,4 | 38,4 | — |
| EfficientAD, Tabellen 10 und 12 (PatchCore, WRN-101, 1 %, 224 px, ohne Zuschnitt) | 94,3 | — | — | — | 79,7 |

Das VisA-Paper nennt weder Auflösung noch Coreset-Größe; ein halber Punkt Abweichung ist durch
die Einstellungen erklärbar. Unser AU-PRO liegt zehn Punkte über den 79,7, die Batzner et al. für
PatchCore angeben; eine Auswertung in Originalauflösung ändert unseren Wert nur um −1,4 bis +2,5
Punkte ([EXP-003](docs/experiments/EXP-003-aupro-resolution.md)). Die Lücke ist also nicht erklärt,
und wir leiten daraus nichts ab.

<p align="center"><img src="assets/results-exp001-vs-published.svg" alt="Dieses PatchCore trifft das VisA-Paper bei der Bild-AUROC (92,0 gegenüber 92,4)" width="100%"></p> Am schwächsten ist PatchCore bei
den beiden Kategorien mit frei liegenden Teilen (macaroni2 mit 0,64, capsules mit 0,75).

**Edge-Pfad auf diesem Laptop** ([EXP-002](docs/experiments/EXP-002-onnx-latency-int8.md)): Batch 1,
256 × 256, Median über 100 Aufrufe; pcb1 mit Memory Bank von 1 % (7.404 Patches); jede
Genauigkeitsstufe mit eigenem konformem Schwellwert. Quelle:
[`results/EXP-002.json`](results/EXP-002.json).

| Laufzeit und Genauigkeit | p50 (ms) | p95 (ms) | Datei (MB) | Bild-AUROC | Pseudoausschuss α = 5 % | Schlupf α = 5 % |
|---|---|---|---|---|---|---|
| PyTorch FP32, GPU (MPS) | 16,0 | 16,4 | — | — | — | — |
| ONNX Runtime FP32, CPU | 33,8 | 35,2 | 123,8 | 0,968 | 9 % | 6 % |
| **ONNX Runtime INT8 (Faltungen), CPU** | **28,3** | 29,0 | 53,1 | **0,969** | 11 % | 6 % |
| ONNX Runtime INT8 (alle Operatoren), CPU | 35,6 | 38,5 | 31,4 | 0,969 | 9 % | 8 % |

**INT8 ist für die Entscheidung unbedenklich, hier aber nur wenig schneller.** Auf drei
Kategorien ändern INT8-Faltungen die Bild-AUROC um +0,2 bis +0,8 Punkte und sind auf dieser CPU
1,07- bis 1,19-mal schneller als FP32; die Heatmaps verlieren mehr (AU-PRO −0,3 bis −1,9 Punkte,
−9,2 mit der 10-%-Bank). Wird auch die Distanzsuche quantisiert, ist ONNX Runtime auf ARM
langsamer als mit FP32. Die Memory Bank bestimmt die CPU-Latenz: 202 ms mit der 10-%-Bank aus
EXP-001 gegenüber 34 ms mit 1 %, bei gleicher Bild-AUROC auf pcb1. **Das sind Laptop-, keine
Edge-Zahlen.**

<p align="center"><img src="assets/results-exp002-latency.svg" alt="INT8-Faltungen laufen auf der Laptop-CPU 7 bis 19 % schneller als FP32 ohne AUROC-Verlust" width="100%"></p>

**Was das nicht zeigt:**

- **Beleuchtungsdrift, andere Kameras oder echte Serienteile.** Die VisA-Fehler wurden von Hand
  unter einem kontrollierten Aufbau erzeugt. Driftmonitor und aufgezeichneter Driftfall kommen in
  Stufe 4.
- **Präzise Garantien pro Kategorie.** 50–101 gute Testbilder je Kategorie messen eine
  Pseudoausschussrate von 1 % als null, eine oder zwei Ausschleusungen; eng sind nur die
  gepoolten Zahlen, und die Prüfung pro Kategorie erkennt nur große Verletzungen
  ([EXP-005](docs/experiments/EXP-005-gate-verdicts-pcb1.md)).
- **Zahlen auf Edge-Hardware.** Für Jetson, Raspberry Pi, TensorRT und OpenVINO gibt es noch kein
  Ergebnis; EXP-002 lief auf einem geteilten Laptop, ein Seed, nur der Modellaufruf (ohne Kamera,
  Skalierung oder I/O).
- **Einen Prüfplatz.** OPC UA, MQTT, der C++-Runner, OTA-Rollout und die Review-Oberfläche sind
  entworfen ([ARCHITECTURE](docs/ARCHITECTURE.md)), nicht gebaut.
- **Ein trainiertes Modell.** Die Baseline baut eine Memory Bank; das destillierte Student-Modell
  (Stufe 1) gibt es noch nicht.

## Dokumentation

Die Dokumentation ist auf Englisch.

| Dokument | Inhalt |
|---|---|
| [PLAN](docs/PLAN.md) | Stufen, Kriterien, Zeitplan, Kürzungen, Budget |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | Gesamtsystem: C4-Kontext und -Container, Komponenten, Datenfluss, Sequenzen, Deployment; gebaut vs. geplant |
| [EVAL_PROTOCOL](docs/EVAL_PROTOCOL.md) | Zielgrößen, Aufteilung, Leakage-Regeln, Metriken, Intervalle, Auswertung nach Teilmengen |
| [DATA_CARD](docs/DATA_CARD.md) | VisA: Quelle, Lizenz, Fingerabdrücke, Umfang, Datenverträge, Lücken |
| [MODEL_CARD](docs/MODEL_CARD.md) | Die PatchCore-Baseline: Einsatzzweck, Einstellungen, Ergebnisse, Grenzen |
| [COMPUTE](docs/COMPUTE.md) | Wo welcher Job läuft, Hardware, Kosten |
| [RISKS](docs/RISKS.md) | Risikoregister |
| [ADRs](docs/adr/README.md) | 21 Entscheidungen: 17 angenommen, 4 vorgeschlagen für spätere Stufen |
| [Experimente](docs/experiments/README.md) · [Fehler](docs/failures/README.md) · [Ergebnisse](docs/results/README.md) | Experimentberichte, Fehleranalysen, Ergebnisübersicht |
| [BUILD_LOG](docs/BUILD_LOG.md) · [CHANGELOG](CHANGELOG.md) | Fortschritt mit Datum, Versionen |
| [PRIOR_ART](docs/PRIOR_ART.md) · [GLOSSARY](docs/GLOSSARY.md) | Verwandte Arbeiten; Fachbegriffe Deutsch–Englisch |

## Aufbau des Repositorys

```text
gutteil/
├── src/gutteil/          # Paket: data, features, patchcore, calibration, decision,
│   │                     #   metrics, bootstrap, evaluate, edge (ONNX/INT8), tracking, cli
│   └── data/             # VisA-Katalog, Datenverträge, Aufteilung, Download
├── tests/                # Unit-, Eigenschafts- und Simulationstests auf synthetischen Bildern
├── scripts/              # Ergebnistabellen, Literaturvergleich, Austauschbarkeit, Prüfbericht,
│                         #   pcb1-Diagnose, Coreset-Benchmark
├── results/              # Ergebnis-JSON, Scores pro Bild, PNGs der Fehlentscheidungen
├── docs/                 # Plan, Architektur, Protokoll, Karten, ADRs, Experimente, Fehler
├── assets/               # Banner und Ergebnisgrafiken (`make figures`)
├── data/                 # heruntergeladene Daten, Caches, ONNX-Dateien (von git ignoriert)
└── .github/              # CI, Vorlagen für Issues und Pull Requests
```

## Entwicklung

```bash
make setup      # uv python install 3.12 && uv sync --frozen
make lint       # ruff check, ruff format --check, mypy --strict
make test       # pytest mit 85-%-Abdeckungsgrenze (synthetische Bilder, keine Downloads)
make data       # VisA + Split-CSV laden, SHA-256 prüfen, entpacken, Datenverträge prüfen
make eval       # EXP-001: 12 Kategorien × 3 Seeds (etwa 1,5 h auf einem M5-Laptop)
make edge       # EXP-002: ONNX-Export, Latenz, statisches INT8
make roi        # EXP-004: Teilbereich gegen Baseline, gepaart (etwa 2 h)
make gate       # EXP-005: Prüfung pro Kategorie und pcb1-Diagnose (Sekunden)
make figures    # Grafiken in assets/ aus den eingecheckten Ergebnissen (CI prüft Aktualität)
```

Python 3.12 mit [uv](https://docs.astral.sh/uv/). Unter macOS laufen Backbone, Coreset und
Nächster-Nachbar-Suche auf Apple MPS, sonst auf der CPU. Die CI unter Linux nutzt
CPU-PyTorch. MLflow-Läufe liegen in `mlflow.db` (von git ignoriert);
`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` zeigt sie an.

## Daten und Rechtliches

- **VisA** (Zou et al., ECCV 2022) wird unter **CC BY 4.0** genutzt; Archiv und Split-Datei sind
  per SHA-256 festgelegt ([DATA_CARD](docs/DATA_CARD.md)). Das Repository enthält den Datensatz
  nicht. Eingecheckte Ergebnisdateien enthalten Scores pro Bild mit VisA-Dateinamen; die PNGs
  der Fehlentscheidungen sind verkleinerte VisA-Bilder mit Heatmap-Overlay (Bearbeitungen unter
  CC BY 4.0).
- **MVTec AD 2 / LOCO** (CC BY-NC-SA 4.0) sind für spätere Stufen geplant; Ergebnisse darauf sind
  nicht kommerziell.
- Die **WideResNet-50-Gewichte** (ImageNet) stammen aus torchvision; die ImageNet-Bedingungen
  beschränken die Nutzung auf nichtkommerzielle Forschung. Ein kommerzieller Einsatz braucht ein
  Backbone mit klaren Bedingungen ([ADR-0014](docs/adr/0014-dinov2-distillation-ddp.md)).
- Einzelheiten zur Namensnennung stehen in [NOTICE](NOTICE).

## Zitieren

Bitte mit den Metadaten in [CITATION.cff](CITATION.cff) zitieren.

## Lizenz

Code: [MIT](LICENSE). Daten: siehe [NOTICE](NOTICE).
