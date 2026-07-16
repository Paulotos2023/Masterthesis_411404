"""
URL Generator
=============
Erstellt zufällige Profil-URLs in 8 Varianten und speichert sie im Ordner "random_urls".

Dieses Skript:
1. Generiert pro Variante eine konfigurierbare Anzahl zufälliger Profil-URLs
2. Speichert jede URL als JSON-Datei im Ordner "random_urls"
3. Leert den Ordner vor jedem Durchlauf

Varianten (2x2x2 Design):
    Faktor A – Rating:      Hoch (492) / Niedrig (352)
    Faktor B – Profilbild:   Vorhanden (1-501) / Fehlt (0)
    Faktor C – Kontext:      High-Stakes (1,2,3) / Low-Stakes (4,5)

    V1: Hoch  | Vorhanden | High-Stakes
    V2: Hoch  | Vorhanden | Low-Stakes
    V3: Hoch  | Fehlt     | High-Stakes
    V4: Hoch  | Fehlt     | Low-Stakes
    V5: Niedrig | Vorhanden | High-Stakes
    V6: Niedrig | Vorhanden | Low-Stakes
    V7: Niedrig | Fehlt     | High-Stakes
    V8: Niedrig | Fehlt     | Low-Stakes

Konfiguration:
    NUM_URLS_PER_VARIANT: Anzahl der zu generierenden URLs pro Variante

Verwendung:
    python3 url_generator.py
    (dann Auswahl: 1 = Varianten, 2 = CSV)

Autor: Masterarbeit Projekt
Datum: Februar 2026
"""

import os
import json
import random
import shutil
import csv
from typing import Dict, Any, List


# ============================================================
# KONFIGURATION
# ============================================================
# Auswahl: 1 = Varianten (random), 2 = Human-Dataset (CSV)
GENERATION_MODE = 2

NUM_URLS_PER_VARIANT = 10  # Anzahl der URLs pro Variante

# Ordner für die generierten URLs
RANDOM_URLS_DIR = "random_urls"

# CSV-Quelle fuer die Vollstaendigkeits-URLs
CSV_PATH = "humandataset.csv"
CSV_ONLY_INCLUDED = True
CSV_DEDUPE = False
# ============================================================


# URL-Schema Konfiguration
BASE_URL = "https://timmteubner.de/survey_img/api.php"

# Faktor A: Rating
RATING_HOCH = 492
RATING_NIEDRIG = 352

# Faktor B: Profilbild
FACE_ID_VORHANDEN_RANGE = (1, 501)  # random.randint inkl. beider Grenzen
FACE_ID_FEHLT = 0

# Faktor C: Kontext (Stakes)
CONTEXT_HIGH_STAKES = [1, 2, 3]
CONTEXT_LOW_STAKES = [4, 5]


# Varianten-Definition (2x2x2 Design)
VARIANTEN = [
    {
        "name": "V1",
        "beschreibung": "Hoch | Vorhanden | High-Stakes",
        "rating": RATING_HOCH,
        "face": "vorhanden",
        "context": CONTEXT_HIGH_STAKES,
    },
    {
        "name": "V2",
        "beschreibung": "Hoch | Vorhanden | Low-Stakes",
        "rating": RATING_HOCH,
        "face": "vorhanden",
        "context": CONTEXT_LOW_STAKES,
    },
    {
        "name": "V3",
        "beschreibung": "Hoch | Fehlt | High-Stakes",
        "rating": RATING_HOCH,
        "face": "fehlt",
        "context": CONTEXT_HIGH_STAKES,
    },
    {
        "name": "V4",
        "beschreibung": "Hoch | Fehlt | Low-Stakes",
        "rating": RATING_HOCH,
        "face": "fehlt",
        "context": CONTEXT_LOW_STAKES,
    },
    {
        "name": "V5",
        "beschreibung": "Niedrig | Vorhanden | High-Stakes",
        "rating": RATING_NIEDRIG,
        "face": "vorhanden",
        "context": CONTEXT_HIGH_STAKES,
    },
    {
        "name": "V6",
        "beschreibung": "Niedrig | Vorhanden | Low-Stakes",
        "rating": RATING_NIEDRIG,
        "face": "vorhanden",
        "context": CONTEXT_LOW_STAKES,
    },
    {
        "name": "V7",
        "beschreibung": "Niedrig | Fehlt | High-Stakes",
        "rating": RATING_NIEDRIG,
        "face": "fehlt",
        "context": CONTEXT_HIGH_STAKES,
    },
    {
        "name": "V8",
        "beschreibung": "Niedrig | Fehlt | Low-Stakes",
        "rating": RATING_NIEDRIG,
        "face": "fehlt",
        "context": CONTEXT_LOW_STAKES,
    },
]


def generate_url_for_variant(variante: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generiert eine URL basierend auf der Varianten-Konfiguration.

    Args:
        variante: Dict mit den Varianten-Parametern (rating, face, context)

    Returns:
        Dict mit 'url', 'face_id', 'rating_id', 'context_id' und 'variante'
    """
    rating_id = variante["rating"]

    if variante["face"] == "vorhanden":
        face_id = random.randint(*FACE_ID_VORHANDEN_RANGE)
    else:
        face_id = FACE_ID_FEHLT

    context_id = random.choice(variante["context"])

    url = f"{BASE_URL}?face_id={face_id}&rating_id={rating_id}&context={context_id}"

    return {
        "url": url,
        "variante": variante["name"],
        "face_id": face_id,
        "rating_id": rating_id,
        "context_id": context_id,
    }


def run_url_generation(num_urls_per_variant: int = NUM_URLS_PER_VARIANT):
    """
    Generiert URLs für alle 8 Varianten und speichert sie als JSON-Dateien.

    Dateinamen-Schema: url_<laufende_nummer>.json
    Jede JSON-Datei enthält zusätzlich die Varianten-Bezeichnung.

    Args:
        num_urls_per_variant: Anzahl der zu generierenden URLs pro Variante
    """
    total_urls = num_urls_per_variant * len(VARIANTEN)

    print("=" * 60)
    print("🔗 URL Generator (8 Varianten)")
    print("=" * 60)
    print(f"   URLs pro Variante: {num_urls_per_variant}")
    print(f"   Anzahl Varianten:  {len(VARIANTEN)}")
    print(f"   Gesamt URLs:       {total_urls}")
    print()

    # 1. Ordner leeren und neu erstellen
    print("📌 Schritt 1: Ordner vorbereiten...")
    if os.path.exists(RANDOM_URLS_DIR):
        shutil.rmtree(RANDOM_URLS_DIR)
        print(f"   🗑️  Ordner '{RANDOM_URLS_DIR}' geleert")
    os.makedirs(RANDOM_URLS_DIR, exist_ok=True)
    print(f"   📁 Ordner '{RANDOM_URLS_DIR}' erstellt")
    print()

    # 2. URLs generieren und speichern
    print("📌 Schritt 2: URLs generieren...")
    print("-" * 60)

    laufende_nummer = 1

    for variante in VARIANTEN:
        print()
        print(f"   📂 {variante['name']}: {variante['beschreibung']}")
        print(f"      Rating: {variante['rating']} | "
              f"Face: {variante['face']} | "
              f"Context: {variante['context']}")
        print()

        for i in range(num_urls_per_variant):
            url_data = generate_url_for_variant(variante)

            # Als JSON speichern
            filename = f"url_{laufende_nummer:02d}.json"
            filepath = os.path.join(RANDOM_URLS_DIR, filename)

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(url_data, f, indent=2, ensure_ascii=False)

            print(f"      {laufende_nummer:03d}. [{url_data['variante']}] {url_data['url']}")
            print(f"           Face: {url_data['face_id']} | "
                  f"Rating: {url_data['rating_id']} | "
                  f"Context: {url_data['context_id']}")

            laufende_nummer += 1

    # 3. Zusammenfassung
    print()
    print("-" * 60)
    print(f"✅ {total_urls} URLs generiert ({num_urls_per_variant} pro Variante)")
    print(f"   Gespeichert in: {RANDOM_URLS_DIR}/")
    print()
    print("   Übersicht:")
    for v in VARIANTEN:
        print(f"     {v['name']}: {v['beschreibung']}")
    print()
    print("📋 Nächster Schritt: Führe scrape_engine.py aus, um die URLs zu scrapen")
    print("=" * 60)


def generate_urls_from_csv(
    csv_path: str = CSV_PATH,
    only_included: bool = CSV_ONLY_INCLUDED,
    dedupe: bool = CSV_DEDUPE,
) -> List[Dict[str, Any]]:
    """
    Liest face_id, rating_id und context aus der CSV und erzeugt eindeutige URL-Datensaetze.

    Returns:
        Liste von Dicts mit 'url', 'face_id', 'rating_id', 'context_id'
    """
    if not os.path.exists(csv_path):
        print(f"   ❌ CSV-Datei '{csv_path}' nicht gefunden!")
        return []

    urls: List[Dict[str, Any]] = []
    seen = set()

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"face_id", "rating_id", "context"}
        if not required.issubset(reader.fieldnames or []):
            print("   ❌ CSV hat nicht alle benoetigten Spalten: face_id, rating_id, context")
            return []

        for row in reader:
            if only_included:
                included = str(row.get("is_included", "")).strip().lower()
                if included not in {"1", "true", "yes"}:
                    continue

            face_id = str(row.get("face_id", "")).strip()
            rating_id = str(row.get("rating_id", "")).strip()
            context_id = str(row.get("context", "")).strip()

            if not face_id or not rating_id or not context_id:
                continue

            key = (face_id, rating_id, context_id)
            if dedupe and key in seen:
                continue
            seen.add(key)

            url = (
                f"{BASE_URL}?face_id={face_id}"
                f"&rating_id={rating_id}&context={context_id}"
            )
            urls.append(
                {
                    "url": url,
                    "face_id": int(face_id),
                    "rating_id": int(rating_id),
                    "context_id": int(context_id),
                }
            )

    return urls


def run_url_generation_from_csv(
    csv_path: str = CSV_PATH,
    only_included: bool = CSV_ONLY_INCLUDED,
    dedupe: bool = CSV_DEDUPE,
):
    """
    Erstellt URL-JSONs aus der CSV-Datei.

    Args:
        csv_path: Pfad zur CSV-Datei
        only_included: Nur Zeilen mit is_included==1 verwenden
        dedupe: Doppelte Kombinationen entfernen
    """
    print("=" * 60)
    print("🔗 URL Generator (CSV)")
    print("=" * 60)
    print(f"   CSV: {csv_path}")
    print(f"   only_included: {only_included}")
    print(f"   dedupe: {dedupe}")
    print()

    print("📌 Schritt 1: URLs aus CSV laden...")
    urls = generate_urls_from_csv(csv_path, only_included=only_included, dedupe=dedupe)
    if not urls:
        return
    print(f"   ✅ {len(urls)} URL(s) aus CSV erzeugt")
    print()

    print("📌 Schritt 2: Ordner vorbereiten...")
    if os.path.exists(RANDOM_URLS_DIR):
        shutil.rmtree(RANDOM_URLS_DIR)
        print(f"   🗑️  Ordner '{RANDOM_URLS_DIR}' geleert")
    os.makedirs(RANDOM_URLS_DIR, exist_ok=True)
    print(f"   📁 Ordner '{RANDOM_URLS_DIR}' erstellt")
    print()

    print("📌 Schritt 3: URLs speichern...")
    print("-" * 60)
    width = max(2, len(str(len(urls))))
    for i, url_data in enumerate(urls, 1):
        filename = f"url_{i:0{width}d}.json"
        filepath = os.path.join(RANDOM_URLS_DIR, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(url_data, f, indent=2, ensure_ascii=False)

        print(
            f"   {i:0{width}d}. {url_data['url']} | "
            f"Face: {url_data['face_id']} | Rating: {url_data['rating_id']} | "
            f"Context: {url_data['context_id']}"
        )

    print()
    print("-" * 60)
    print(f"✅ {len(urls)} URLs generiert (CSV)")
    print(f"   Gespeichert in: {RANDOM_URLS_DIR}/")
    print("📋 Naechster Schritt: Führe scraper.py aus, um die URLs zu scrapen")
    print("=" * 60)


if __name__ == "__main__":
    if GENERATION_MODE == 1:
        run_url_generation(num_urls_per_variant=NUM_URLS_PER_VARIANT)
    elif GENERATION_MODE == 2:
        run_url_generation_from_csv(
            csv_path=CSV_PATH,
            only_included=CSV_ONLY_INCLUDED,
            dedupe=CSV_DEDUPE,
        )
    else:
        print("❌ Ungueltige GENERATION_MODE. Erlaubt: 1 (random) oder 2 (CSV)")
