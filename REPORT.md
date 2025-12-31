# Report: Shot Decision Optimizer

**Projekt:** Big Data 
**Datum:** 31.12.2025

---

## 1. Problemstellung, Ansatz und Lösung

### 1.1 Forschungsziel

Die traditionelle Basketball-Analyse stützt sich stark auf deskriptive Statistiken und post hoc Visualisierungen wie Heatmaps, die zwar Leistungs Hotspots aufzeigen, jedoch keine prädiktive, kontextsensitive Entscheidungshilfe in Echtzeit bieten. Die zentrale Problemstellung dieses Projekts war die Konzeption und Implementierung eines **Shot Decision Optimizer**; eines datengestützten Systems zur Quantifizierung der Wurfqualität in der NBA.

Das Forschungsziel war es, von einer reinen Vergangenheitsbetrachtung zu einer prädiktiven Analyse überzugehen. Anstelle der Frage „Woher trifft ein Spieler?“ sollte die Frage „Wie hoch ist die Erfolgswahrscheinlichkeit eines Wurfes unter Berücksichtigung aller relevanten kontextuellen Faktoren?“ beantwortet werden. Hierzu wurde die Metrik **xPts (Expected Points)** entwickelt, die das Produkt aus der vorhergesagten Trefferwahrscheinlichkeit und dem Punktewert des Wurfes darstellt:

$xPts = P(\text{Make}) \times \text{Shot Value}$

Dieses System ermöglicht eine objektive Bewertung der Entscheidungsfindung von Spielern und bildet die Grundlage für strategische Optimierungen im Offensivspiel.

### 1.2 Von Rohdaten zur Inferenz

Die entwickelte Pipeline folgt einem stringenten logischen Aufbau, der den „Roten Faden“ von der Datenakquise bis zur finalen Modellinferenz bildet:

1.  **Datenakquise und -speicherung:** Mittels der `nba_api` wurden Rohdaten der `ShotChartDetail` und `PlayByPlayV3` Endpunkte für mehrere Saisons extrahiert. Die Implementierung in `utils/load_data_utils.py` kapselt diese Logik und speichert die Daten effizient im **Parquet-Format**, um schnelle Lesezugriffe für die nachfolgenden Analyseschritte zu gewährleisten.

2.  **Explorative Datenanalyse (EDA):** Das Skript `scripts/eda.py` nutzt Funktionen aus `utils/eda_utils.py`, um ein tiefes Verständnis der Daten zu erlangen. Analysiert wurden Verteilungen (z.B. Wurfdistanz), Korrelationen (z.B. Wurfeffizienz vs. verbleibende Zeit) und Trends über Saisons hinweg. Diese Phase war entscheidend, um Hypothesen für das Feature Engineering zu validieren.

3.  **Feature Engineering:** Dies war der Kern der Wertschöpfung. In `utils/feature_engineering_utils.py` wurden über 30 Features implementiert, die sich in vier Kategorien einteilen lassen:
    *   **Geometrische Features:** `SHOT_ANGLE`, `CUSTOM_SHOT_ZONE`
    *   **Kontext-Features:** `SHOTCLOCK` (aufwändig aus Play-by-Play-Daten rekonstruiert), `TIME_REMAINING`
    *   **Historische Spieler-Features:** `PLAYER_SEASON_FG_PCT`, `PLAYER_ZONE_FG_PCT`, `LAST_5_SHOTS_MADE` (Momentum), die über `rolling()` und `shift()` leakagefrei berechnet wurden.
    *   **Gegner-Features:** `OPP_DEF_STRENGTH`

4.  **Modellierung und Training:** In `utils/logreg_modeling_utils.py` und `utils/xg_boost_modeling_utils.py` wurden zwei komplementäre Modellierungsansätze implementiert: **Logistische Regression** für Interpretierbarkeit und **XGBoost** für die Erfassung nicht linearer Zusammenhänge. Die Trainingspipeline, orchestriert in `scripts/xg_boost_modeling.py`, umfasste ein chronologisches Train Test Split nach Saisons, um die Vorhersage auf zukünftigen Daten realistisch zu simulieren.

5.  **Evaluation und Inferenz:** Die Modelle wurden nicht nur anhand klassischer Metriken (AUC-ROC, Log-Loss), sondern auch über spiel aggregierte `xPts`-Werte evaluiert. Diese Makro Validierung prüft, ob die Summe der vorhergesagten `xPts` mit dem tatsächlichen Spielergebnis korreliert, was für die praktische Relevanz des Modells entscheidend ist.


### 1.3 Modulare Architektur

Die strikte Trennung von Logik in den `utils`-Modulen und deren Orchestrierung in den `scripts`-Notebooks war ein fundamentaler Architekturansatz. Diese Modularität ermöglichte eine effiziente, parallele Entwicklung:

*   **`eda_utils.py`:** Standardisierte Analysefunktionen, die teamübergreifend für schnelle Datenvalidierung genutzt werden konnten.
*   **`feature_engineering_utils.py`:** Komplexe Berechnungen (z.B. `calculate_shot_clock_from_pbp`) wurden als eigenständige, testbare Einheiten gekapselt.
*   **`logreg_modeling_utils.py` & `xg_boost_modeling_utils.py`:** Die gesamte Pipeline von Preprocessing über Training bis zur Evaluation wurde als wiederverwendbare Funktion (z.B. `build_pipeline`, `evaluate_model`) strukturiert.


---

## 2. Technische Dokumentation

### 2.1 Dokumentation Daten

#### 2.1.1 Datenprovenienz und -schema

Die Datengrundlage des Projekts bilden zwei Endpunkte der offiziellen **NBA Stats API**:

1.  **ShotChartDetail:** Liefert detaillierte Informationen zu jedem Wurfversuch, inklusive XY-Koordinaten, Spieler-IDs und deskriptiven Metadaten.
2.  **PlayByPlayV3:** Stellt einen chronologischen Log aller Spielereignisse bereit, der zur Rekonstruktion dynamischer Kontextfeatures wie der Shot Clock unerlässlich war.

Die Daten wurden für die Saisons 2016-17 bis 2024-25 extrahiert und umfassen mehrere Millionen Wurfereignisse.

**Architektonische Entscheidung zur Datenspeicherung:**
Die Rohdaten sowie die prozessierten, mit Features angereicherten Daten wurden im **Apache Parquet-Format** gespeichert. Diese Entscheidung wurde bewusst getroffen, um Big-Data-Anforderungen zu adressieren:
*   **Effizienz:** Parquet ist ein spaltenbasiertes Speicherformat. Analytische Abfragen, die typischerweise nur eine Teilmenge der Spalten benötigen (z.B. `GROUP BY PLAYER_ID`), können Datenblöcke überspringen und sind dadurch signifikant performanter als bei zeilenbasierten Formaten wie CSV.
*   **Kompression:** Parquet bietet eine hocheffiziente Kompression, was die Speicherkosten und I/O-Latenz reduziert.
*   **Schema-Evolution:** Das Format unterstützt die Weiterentwicklung des Datenschemas, was für iterative Feature-Engineering-Zyklen vorteilhaft ist.

Die Verzeichnisstruktur `data/raw` und `data/processed` sorgt für eine klare Trennung der Datenintegritätsstufen und unterstützt reproduzierbare Analyse-Pipelines.
