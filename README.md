# Masterthesis_411404 — Trust-Analyse von Online-Profilen mit LLMs

Code zur Masterarbeit: Untersuchung, wie verschiedene Large Language Models (LLMs)
die **Vertrauenswürdigkeit von Online-Profilen** anhand von Screenshots bewerten.
Es werden mehrere Provider (Mistral, OpenAI, Google Gemini, Anthropic), Prompt-Strategien
und Sampling-Temperaturen verglichen.

## Pipeline im Überblick

Die drei Skripte werden **in dieser Reihenfolge** ausgeführt:

| Schritt | Skript | Aufgabe |
|--------|--------|---------|
| 1 | `url_generator.py` | Erzeugt Profil-URLs und speichert sie als JSON in `random_urls/` |
| 2 | `scraper.py` | Öffnet jede URL mit Playwright, erstellt Screenshots → `scraped_data_screenshots/` |
| 3 | `analyzer.py` | Schickt Screenshots an die LLM-API, speichert Bewertungen → `analyzer_results_screenshots/` |
| 4 | `statistical_analysis.py` | Berechnet alle Statistiken der Arbeit aus den Ergebnis-CSVs → `results_statistics/` |

> Hinweis: `random_urls/`, `scraped_data_screenshots/` (inkl. Screenshots) und
> `analyzer_results_screenshots/` (Ergebnis-CSVs) sind bereits im Repo enthalten.
> Um `analyzer.py` erneut laufen zu lassen, reichen die vorhandenen Screenshots —
> die Schritte 1 und 2 müssen dafür nicht wiederholt werden.

## ⚠️ Fehlende Datendateien (müssen ergänzt werden)

Aus Gründen der **Sensibilität der Daten**
wurden zwei CSV-Dateien bewusst aus dem Repository **entfernt**. Wer den Code nutzen
möchte, muss sie selbst im Projekt-Hauptverzeichnis ergänzen:

- **`humandataset.csv`** — benötigte Spalten: `face_id`, `rating_id`, `context`,
  `pkey`, `period`, `is_included`; für die statistische Auswertung zusätzlich
  `response_trust` (menschlicher Trust-Score 1–7) und `attractiveness`
- **`demographic_data-1.csv`** — benötigte Spalten: `pkey`, `p_age`, `p_sex`,
  `p_ethnicity`, `p_nationality`, `p_language`, `p_student`, `p_employmemt`

Ohne diese Dateien:
- funktioniert `url_generator.py` im Standardmodus (`GENERATION_MODE = 2`, CSV-basiert) **nicht**.
  Alternativ kann `GENERATION_MODE = 1` (rein zufällige URLs) gesetzt werden — dafür
  werden die CSVs nicht gebraucht.
- fallen die Prompt-Strategien **5 (Person-Shot)** und **6 (Person-Shot Session)** in
  `analyzer.py` zurück bzw. sind nicht verfügbar. Die Strategien 1–4 funktionieren ohne die CSVs.
- läuft `statistical_analysis.py` **nicht**, da der Vergleich mit den menschlichen
  Urteilen die `humandataset.csv` voraussetzt.

## Voraussetzungen

- **Python 3.10+**
- **Playwright** inkl. Chromium-Browser (für das Scraping)
- **ngrok** (für `analyzer.py`): Die Screenshots werden über einen lokalen HTTP-Server
  + ngrok-Tunnel öffentlich bereitgestellt, damit die LLM-Vision-APIs sie per URL laden können.
  ngrok muss installiert und mit einem eigenen Account authentifiziert sein
  (`ngrok config add-authtoken <TOKEN>`). Download: https://ngrok.com/download
- Mindestens **ein API-Key** des gewünschten LLM-Providers.

## Installation

```bash
# 1. Abhängigkeiten installieren
pip install -r requirements.txt

# 2. Playwright-Browser installieren
playwright install chromium

# 3. API-Keys konfigurieren
cp .env.example .env
#   → .env öffnen und den Key des gewünschten Providers eintragen

# 4. (Optional, für CSV-Modus & Strategien 5/6)
#   humandataset.csv und demographic_data-1.csv ins Hauptverzeichnis legen
```

## Ausführung

```bash
# Schritt 1: URLs generieren (nur nötig, wenn random_urls/ neu erzeugt werden soll)
python3 url_generator.py

# Schritt 2: Screenshots scrapen (nur nötig, wenn Screenshots neu erzeugt werden sollen)
python3 scraper.py

# Schritt 3: LLM-Analyse (ngrok muss verfügbar sein)
python3 analyzer.py

# Schritt 4: Statistische Auswertung (benötigt humandataset.csv im Hauptverzeichnis)
python3 statistical_analysis.py
```

## Konfiguration

Die wichtigsten Parameter stehen jeweils oben im Skript im Abschnitt `KONFIGURATION`:

- **`analyzer.py`**: `LLM_PROVIDER` (`mistral` / `openai` / `gemini` / `anthropic`),
  `PROMPT_STRATEGIES` (1–6), `TEMPERATURE` (0.0 / 1.0 / 1.5), `DATASET_RANGE`.
- **`url_generator.py`**: `GENERATION_MODE` (1 = zufällige Varianten, 2 = CSV-basiert),
  `NUM_URLS_PER_VARIANT`.

### Prompt-Strategien (analyzer.py)

| Nr. | Name | Beschreibung |
|-----|------|--------------|
| 1 | Zero-Shot | Direkte Bewertungsaufforderung |
| 2 | Chain-of-Thought | Schrittweise Analyse vor der Bewertung |
| 3 | Few-Shot | Bewertung mit Beispielen |
| 4 | In-Group Persona | Perspektive eines erfahrenen Online-Nutzers |
| 5 | Person-Shot | Demografische Persona des realen Probanden (benötigt CSVs) |
| 6 | Person-Shot Session | Wie 5, aber Multi-Turn über alle 10 Profile einer Person (nur OpenAI, benötigt CSVs) |

## Ergebnisse der Experimente

Alle CSV-Ergebnisse der verschiedenen Experimente liegen im Ordner
**`analyzer_results_screenshots/`**. Jede Datei entspricht einer Kombination aus
Modell, Temperatur und ggf. Prompt-Strategie. Der Dateiname folgt dem Schema
`results_<Modell>_T=<Temperatur>[_<Strategie>].csv`, z. B.:

- `results_ChatGPT4o_T=0.csv`, `results_ChatGPT4o_T=1,5.csv`
- `results_ChatGPT4o_T=default_zero_shot.csv`,
  `results_ChatGPT4o_T=default_persona_single_turn.csv`,
  `results_ChatGPT4o_T=default_persona_multi_turn.csv`
- `results_Gemini_Flash_2.0_T=0.0.csv`, `..._T=1.0.csv`, `..._T=1.5.csv`
- `results_Mistral_Large_T=0.0.csv`, `results_Mistral_large_t=1.5.csv`, `..._t=default.csv`
- `results_claude_sonnet_t=0.csv`, `..._t=1.0.csv`, `..._T=default.csv`

Getestete Modelle: **ChatGPT-4o**, **Gemini Flash 2.0**, **Mistral Large**,
**Claude Sonnet** — jeweils bei den Temperaturen 0.0, 1.0, 1.5 und default.

Spalten der CSV-Dateien: `Dataset`, `Context_ID`, `Face_ID`, `Rating` (im Profil
angezeigte Sternebewertung, 3.50–5.00), `KI_Score` (vom LLM vergebene
Vertrauenswürdigkeit 1–7).

## Statistische Auswertung

`statistical_analysis.py` berechnet alle in der Arbeit berichteten Statistiken
aus den Ergebnis-CSVs und der `humandataset.csv`: die Hypothesentests H1–H5
(u. a. Wilcoxon, TOST, Pitman-Morgan, Bootstrap, Spearman, Glass's Delta), die
Zusatzanalysen zu Plattformkontext und Porträt-Attraktivität, das explorative
Follow-up (Persona / Multi-Turn) sowie die Score-Stabilität zwischen den
Temperaturläufen. Die Modell-Zeilen werden dabei über die Dataset-Nummer den
Zeilen der `humandataset.csv` zugeordnet und pro Paar verifiziert.

Ausgaben im Ordner `results_statistics/`:

- **`thesis_tables.csv`** — die Tabellen aus Kapitel 4 der Arbeit plus
  Zusatzanalysen, im Format der Arbeit gerundet (Semikolon-getrennt)
- **`summary_all_runs.csv`** — alle Kennzahlen pro Lauf in voller Präzision,
  inklusive Robustheitschecks (Shapiro-Wilk, Vorzeichentest, t-Test, Levene, F-Test)

Der Bootstrap ist mit festem Seed (411404) reproduzierbar.

## Projektstruktur

```
.
├── url_generator.py              # Schritt 1: URL-Generierung
├── scraper.py                    # Schritt 2: Screenshot-Scraping (Playwright)
├── analyzer.py                   # Schritt 3: LLM-Analyse
├── statistical_analysis.py       # Schritt 4: Statistische Auswertung
├── requirements.txt
├── .env.example                  # Vorlage für API-Keys
├── random_urls/                  # generierte URL-JSONs
├── scraped_data_screenshots/     # Screenshots + metadata.json pro Profil
├── analyzer_results_screenshots/ # Ergebnis-CSVs pro Modell/Temperatur
└── results_statistics/           # thesis_tables.csv + summary_all_runs.csv
```