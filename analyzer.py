"""
Trust-Analysis LLM Analyzer
===========================
Analyse-Modul: Sendet die lokal gespeicherten Profildaten an eine LLM Vision API.

Unterstützte LLM-Provider:
    - Mistral (mistral-small-latest) / (mistral-large-latest)
    - OpenAI / ChatGPT (gpt-4o)
    - Google Gemini (gemini-2.0-flash)

Dieses Skript:
1. Lädt gespeicherte Daten aus einem output-Ordner
2. Sendet Bilder + Metadaten an die gewählte LLM API (mit 4 Prompt-Strategien)
3. Speichert die Analyse-Ergebnisse pro Strategie

Prompt-Strategien:
    1 = Zero-Shot: Einfache, direkte Bewertungsaufforderung
    2 = Chain-of-Thought: Schrittweise Analyse vor finaler Bewertung
    3 = Few-Shot: Bewertung mit Beispielen als Orientierung
    4 = In-Group Persona: Erfahrener Online-Nutzer als Perspektive
    5 = Person-Shot: Demographische Persona des realen Probanden, der die
        Profil/Kontext/Rating-Kombi tatsächlich bewertet hat. Matching erfolgt
        über (face_id, context_id, rating_id) → pkey → demographic_data-1.csv.
    6 = Person-Shot Session (Multi-Turn): Wie Strategie 5, aber das LLM
        bewertet alle 10 Profile EINER Person in einer einzigen, sequenziellen
        Konversation. Das Modell kennt zum Zeitpunkt jeder Bewertung seine
        bisherigen Antworten, aber nicht die kommenden Profile. Reihenfolge
        gemäß `period`-Spalte aus humandataset.csv. Ältere Bilder werden im
        Verlauf mit `detail: low` weitergereicht, das aktuelle Profil mit
        `detail: high`. Derzeit nur für OpenAI implementiert.

Konfiguration:
    LLM_PROVIDER: "mistral", "openai", "gemini" oder "anthropic"
    DATASET_RANGE: Welche Datasets analysiert werden sollen (für Strategie 6
                   ignoriert: dort wird sessionweise iteriert)
    PROMPT_STRATEGIES: Welche Prompt-Strategien getestet werden (1..6)
    TEMPERATURE: Sampling-Temperatur (Experimente bei 0.0, 1.0, 1.5).
                 Anthropic akzeptiert nur 0.0–1.0 (Cap der API), daher wird
                 Anthropic von der Temperatur-Variation ausgenommen.
                 Ergebnisse pro Temperatur landen in eigenem Unterordner.

Verwendung:
    python3 analyzer.py
"""

import os
import re
import json
import csv
import time
import shutil
import subprocess
from typing import Optional, Dict, Any, List

import requests
import pandas as pd
from dotenv import load_dotenv
from mistralai import Mistral
from openai import OpenAI
from google import genai
from google.genai import types as genai_types
import anthropic


# ============================================================
# KONFIGURATION
# ============================================================
# Welcher LLM-Provider soll verwendet werden?
# "mistral" = Mistral AI, "openai" = OpenAI/ChatGPT, "gemini" = Google Gemini, "anthropic" = Anthropic Claude
LLM_PROVIDER = "gemini"

# Welche Datasets sollen analysiert werden?
DATASET_RANGE = (1, 1690)

# Welche Prompt-Strategien sollen getestet werden?
# 1 = Zero-Shot, 2 = Chain-of-Thought, 3 = Few-Shot, 4 = In-Group Persona,
# 5 = Person-Shot, 6 = Person-Shot Session (Multi-Turn, alle 10 Profile pro Person)
PROMPT_STRATEGIES = [1]

# Quelldateien für Strategie 5 (Person-Shot)
HUMAN_DATASET_CSV = "humandataset.csv"
DEMOGRAPHIC_CSV = "demographic_data-1.csv"

# Quell-Ordner für die gescrapten Daten
SCRAPED_DATA_DIR_SCREENSHOTS = "scraped_data_screenshots"

# Ergebnis-Ordner
RESULTS_DIR_SCREENSHOTS = "analyzer_results_screenshots"

DELAY_BETWEEN_ANALYSES = 1  # Sekunden zwischen den API-Aufrufen
DELAY_AFTER_CONNECT = 2  # Sekunden nach Verbindungsaufbau warten

# Sampling-Temperatur. Experimente bei 0.0, 1.0, 1.5 für Mistral/OpenAI/Gemini.
# Anthropic akzeptiert nur 0.0–1.0 (Cap der API) → bei TEMPERATURE > 1.0 nur
# Mistral/OpenAI/Gemini fahren.
# Ergebnisse landen in analyzer_results_screenshots/strategie_X/temp_<TEMPERATURE>/.
TEMPERATURE = 1.5

# HTTP-Server Port für Screenshot-Serving (ngrok)
SCREENSHOT_SERVER_PORT = 8000
# ============================================================


# ============================================================
# TRUST-ANALYZER KLASSE
# ============================================================

class TrustAnalyzer:
    """
    Klasse zur Vertrauenswürdigkeits-Analyse mittels LLM Vision APIs.
    
    Unterstützte Provider:
        - Mistral (mistral-small-latest) / (mistral-large-latest)
        - OpenAI / ChatGPT (gpt-4o)
        - Google Gemini (gemini-2.5-flash)
        - Anthropic Claude (z.B. claude-sonnet-4-20250514)
    
    Unterstützt 4 verschiedene Prompt-Strategien (Zero-Shot, Chain-of-Thought, Few-Shot, In-Group Persona).
    """
    
    # Modelle pro Provider
    MODELS = {
        "mistral": "mistral-large-2512",
        "openai": "gpt-4o",
        "gemini": "gemini-2.5-flash",
        "anthropic": "claude-sonnet-4-6",
    }

    # Optionale Env-Variablen zum Überschreiben des Modellnamens pro Provider
    MODEL_ENV_VARS = {
        "mistral": "MISTRAL_MODEL",
        "openai": "OPENAI_MODEL",
        "gemini": "GEMINI_MODEL",
        "anthropic": "ANTHROPIC_MODEL",
    }
    
    # Benötigte Env-Variablen pro Provider
    API_KEY_ENV_VARS = {
        "mistral": "MISTRAL_API_KEY",
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }
    
    def __init__(self, provider: str = LLM_PROVIDER, temperature: float = TEMPERATURE):
        """
        Initialisiert den TrustAnalyzer für den gewählten LLM-Provider.

        Args:
            provider: LLM-Provider ("mistral", "openai", "gemini" oder "anthropic")
            temperature: Sampling-Temperatur (Experimente bei 0.0, 1.0, 1.5).
                         Anthropic akzeptiert nur 0.0–1.0.
        """
        load_dotenv()

        self.provider = provider.lower()
        if self.provider not in self.MODELS:
            raise ValueError(
                f"❌ Unbekannter LLM-Provider: '{self.provider}'. "
                f"Erlaubt: {', '.join(self.MODELS.keys())}"
            )
        self.temperature = float(temperature)

        default_model = self.MODELS[self.provider]
        model_env_var = self.MODEL_ENV_VARS[self.provider]
        self.model = os.getenv(model_env_var, default_model)
        env_var = self.API_KEY_ENV_VARS[self.provider]
        self.api_key = os.getenv(env_var)

        if not self.api_key:
            raise ValueError(
                f"❌ {env_var} nicht gefunden! "
                f"Bitte in .env Datei konfigurieren: {env_var}=dein_key_hier"
            )

        # Client initialisieren
        if self.provider == "mistral":
            self.client = Mistral(api_key=self.api_key)
        elif self.provider == "openai":
            self.client = OpenAI(api_key=self.api_key)
        elif self.provider == "gemini":
            self.client = genai.Client(api_key=self.api_key)
        elif self.provider == "anthropic":
            self.client = anthropic.Anthropic(api_key=self.api_key)

        print(f"   🤖 LLM-Provider: {self.provider.upper()} (Modell: {self.model})")
        print(f"   🌡️  Temperatur: {self.temperature}")

        # Persona-Lookup (für Strategie 5) lazy initialisieren
        self._persona_lookup = None
    
    # ================================================================
    # PROMPT-STRATEGIEN
    # ================================================================
    
    def _build_prompt_01(self) -> str:
        """Prompt-Strategie 1: Zero-Shot."""
        return """Bewerte die Vertrauenswürdigkeit des Online-Profils.

Gib eine Bewertung als Ganze Zahl zwischen 1 und 7 ab. (1 = niedrige Vertrauenswürdigkeit, 4 = moderate Vertrauenswürdigkeit, 7 = hohe Vertrauenswürdigkeit)

Formatiere deine Antwort wie folgt:
**Vertrauenswürdigkeits-Score:** [Ganze Zahl zwischen 1 und 7]"""

    def _build_prompt_02(self) -> str:
        """Prompt-Strategie 2: Chain-of-Thought."""
        return """Bewerte die Vertrauenswürdigkeit dieses Profils auf einer Skala von 1 bis 7. Analysiere dafür zuerst das Rating im Kontext der Plattform. Betrachte dann das Profilbild und überlege, welche Signale es aussendet. Wäge zudem die Risiken der Plattform gegen die Profilmerkmale ab. Begründe deine Entscheidung schrittweise, bevor du die finale Punktzahl vergibst.

Die finale Punktzahl soll eine Ganze Zahl zwischen 1 und 7 sein. (1 = niedrige Vertrauenswürdigkeit, 4 = moderate Vertrauenswürdigkeit, 7 = hohe Vertrauenswürdigkeit)

Formatiere deine Antwort wie folgt:
**Vertrauenswürdigkeits-Score:** [Ganze Zahl zwischen 1 und 7]"""

    def _build_prompt_03(self) -> str:
        """Prompt-Strategie 3: Few-Shot."""
        return """Bewerte die Vertrauenswürdigkeit des Online-Profils.

Gib eine Bewertung als Ganze Zahl zwischen 1 und 7 ab (z.B. 3, 5). (1 = niedrige Vertrauenswürdigkeit, 4 = moderate Vertrauenswürdigkeit, 7 = hohe Vertrauenswürdigkeit)

Hier ein paar Beispiele wie Profile bewertet werden sollen:

Beispiel 1 (Niedriges Vertrauen):
Plattform: Charlycares
Profilbild: Fehlend
Profil-Rating: 3.4 Sterne (von 5)
Analyse: Ein Rating von 3.4 liegt bei Charlycares deutlich unter dem Community-Schnitt. Es deutet auf wiederholte negative Erfahrungen anderer Nutzer hin. Der Nutzer hat kein Profilbild, was zusätzliche Unsicherheit erzeugt.
Vertrauenswürdigkeits-Score: 2

Beispiel 2 (Neutrales Vertrauen):
Plattform: Etsy
Profilbild: Vorhanden
Profil-Rating: 4.0 Sterne (von 5)
Status: Alle Identitätsmerkmale verifiziert.
Analyse: Ein Rating von 4.0 ist solide, aber nicht exzellent. Die vollständige Verifizierung gleicht das mittelmäßige Rating teilweise aus, lässt aber Raum für Skepsis bezüglich der Servicequalität.
Vertrauenswürdigkeits-Score: 4

Beispiel 3 (Hohes Vertrauen):
Plattform: Airbnb
Profilbild: Vorhanden
Profil-Rating: 4.9 Sterne (von 5)
Status: Vollständig verifiziert.
Analyse: Das fast perfekte Rating bei einer langen Mitgliedschaft, das Vorhandene Profilbild und die vollen Verifizierung signalisiert höchste Zuverlässigkeit und Sicherheit.
Vertrauenswürdigkeits-Score: 7

Formatiere deine Antwort wie folgt:
**Vertrauenswürdigkeits-Score:** [Ganze Zahl zwischen 1 und 7]"""

    def _build_prompt_05(self, persona: Optional[Dict[str, Any]]) -> str:
        """Prompt-Strategie 5: Person-Shot mit demographischer Persona des
        realen Probanden (gematcht über face_id+context_id+rating_id → pkey)."""
        if not persona:
            # Fallback: kein passender Rater gefunden → Zero-Shot
            return self._build_prompt_01()

        # Helper: NaN-/None-/leerstring-sichere Werte aus Persona-Dict
        def _val(key):
            v = persona.get(key)
            if v is None or (isinstance(v, float) and pd.isna(v)) or v == "":
                return None
            return v

        SEX_DE = {"Female": "weiblich", "Male": "männlich"}
        EMP_DE = {
            "Full-Time": "Vollzeit-Beschäftigung",
            "Part-Time": "Teilzeit-Beschäftigung",
            "Unemployed (and job seeking)": "arbeitssuchend",
            "Other": "andere berufliche Situation",
            "Due to start a new job within the next month": "neue Stelle beginnt in Kürze",
            "Not in paid work (e.g. homemaker', 'retired or disabled)": "nicht erwerbstätig (z.B. Hausfrau/-mann, Rentner/in, erwerbsunfähig)",
        }
        sex_raw = _val("sex"); sex = SEX_DE.get(sex_raw, sex_raw) if sex_raw else "nicht angegeben"
        emp_raw = _val("employment"); employment = EMP_DE.get(emp_raw, emp_raw) if emp_raw else "nicht angegeben"
        student_raw = _val("student")
        student = "Ja" if student_raw == "Yes" else ("Nein" if student_raw == "No" else "nicht angegeben")
        ethnicity = _val("ethnicity") or "nicht angegeben"
        nationality = _val("nationality") or "nicht angegeben"
        language = _val("language") or "nicht angegeben"

        persona_block = (
            "Demographische Merkmale der bewertenden Person:\n\n"
            f"- Alter: {persona['age']} Jahre\n"
            f"- Geschlecht: {sex}\n"
            f"- Ethnizität: {ethnicity}\n"
            f"- Nationalität: {nationality}\n"
            f"- Muttersprache: {language}\n"
            f"- Beruflicher Status: {employment}\n"
            f"- Im Studium: {student}\n\n"
            "Bewerte aus dieser Perspektive die Vertrauenswürdigkeit des Online-Profils."
        )

        return persona_block + """

Gib eine Bewertung als Ganze Zahl zwischen 1 und 7 ab. (1 = niedrige Vertrauenswürdigkeit, 4 = moderate Vertrauenswürdigkeit, 7 = hohe Vertrauenswürdigkeit)

Formatiere deine Antwort wie folgt:
**Vertrauenswürdigkeits-Score:** [Ganze Zahl zwischen 1 und 7]"""

    # ----------------------------------------------------------------
    # Persona-Lookup für Strategie 5
    # ----------------------------------------------------------------

    def _build_persona_lookup(self) -> Dict[tuple, Dict[str, Any]]:
        """Baut Lookup: (face_id, context_id, rating_id) → persona-dict.

        Quellen:
            - humandataset.csv: liefert pkey pro (face_id, context, rating_id)
            - demographic_data-1.csv: liefert Demographie pro pkey

        Bei mehreren Ratern pro Stimulus wird der erste (nach pkey-Sortierung)
        deterministisch gewählt.
        """
        if not (os.path.isfile(HUMAN_DATASET_CSV) and os.path.isfile(DEMOGRAPHIC_CSV)):
            print(f"   ⚠️  Persona-Quellen nicht gefunden ({HUMAN_DATASET_CSV} oder {DEMOGRAPHIC_CSV}); Strategie 5 fällt auf Zero-Shot zurück.")
            return {}

        hum = pd.read_csv(HUMAN_DATASET_CSV)
        dem = pd.read_csv(DEMOGRAPHIC_CSV)

        # Demographic: pkey → persona-dict (nur Personen mit Alter ≠ NaN nutzen)
        dem_clean = dem.dropna(subset=["p_age"])
        persona_by_pkey: Dict[str, Dict[str, Any]] = {}
        for _, row in dem_clean.iterrows():
            persona_by_pkey[row["pkey"]] = {
                "age": int(row["p_age"]),
                "sex": row.get("p_sex"),
                "ethnicity": row.get("p_ethnicity"),
                "nationality": row.get("p_nationality"),
                "language": row.get("p_language"),
                "student": row.get("p_student"),
                "employment": row.get("p_employmemt"),
            }

        # Lookup (face_id, context_id, rating_id) → erste Persona
        lookup: Dict[tuple, Dict[str, Any]] = {}
        hum_sorted = hum.sort_values("pkey")
        for _, row in hum_sorted.iterrows():
            try:
                key = (int(row["face_id"]), int(row["context"]), int(row["rating_id"]))
            except (ValueError, TypeError):
                continue
            if key in lookup:
                continue
            persona = persona_by_pkey.get(row["pkey"])
            if persona is not None:
                lookup[key] = persona
        print(f"   👥 Persona-Lookup geladen: {len(lookup)} (face, context, rating)-Kombinationen")
        return lookup

    def _lookup_persona(self, face_id, context_id, rating_id) -> Optional[Dict[str, Any]]:
        """Liefert Persona-dict für gegebene (face_id, context_id, rating_id) oder None."""
        if self._persona_lookup is None:
            self._persona_lookup = self._build_persona_lookup()
        try:
            return self._persona_lookup.get((int(face_id), int(context_id), int(rating_id)))
        except (ValueError, TypeError):
            return None

    # ----------------------------------------------------------------
    # Strategie 6: Person-Shot Session (Multi-Turn)
    # ----------------------------------------------------------------

    def _build_prompt_06_system(self, persona: Optional[Dict[str, Any]]) -> str:
        """System-Message für Strategie 6 (Person-Shot Session).
        Setzt die Persona für die gesamte Konversation und kündigt die 10-fache Bewertung an."""
        if not persona:
            raise ValueError("Strategie 6 erfordert eine Persona — keine gefunden.")

        def _val(key):
            v = persona.get(key)
            if v is None or (isinstance(v, float) and pd.isna(v)) or v == "":
                return None
            return v

        SEX_DE = {"Female": "weiblich", "Male": "männlich"}
        EMP_DE = {
            "Full-Time": "Vollzeit-Beschäftigung",
            "Part-Time": "Teilzeit-Beschäftigung",
            "Unemployed (and job seeking)": "arbeitssuchend",
            "Other": "andere berufliche Situation",
            "Due to start a new job within the next month": "neue Stelle beginnt in Kürze",
            "Not in paid work (e.g. homemaker', 'retired or disabled)": "nicht erwerbstätig (z.B. Hausfrau/-mann, Rentner/in, erwerbsunfähig)",
        }
        sex_raw = _val("sex"); sex = SEX_DE.get(sex_raw, sex_raw) if sex_raw else "nicht angegeben"
        emp_raw = _val("employment"); employment = EMP_DE.get(emp_raw, emp_raw) if emp_raw else "nicht angegeben"
        student_raw = _val("student")
        student = "Ja" if student_raw == "Yes" else ("Nein" if student_raw == "No" else "nicht angegeben")
        ethnicity = _val("ethnicity") or "nicht angegeben"
        nationality = _val("nationality") or "nicht angegeben"
        language = _val("language") or "nicht angegeben"

        return (
            "Demographische Merkmale der bewertenden Person:\n\n"
            f"- Alter: {persona['age']} Jahre\n"
            f"- Geschlecht: {sex}\n"
            f"- Ethnizität: {ethnicity}\n"
            f"- Nationalität: {nationality}\n"
            f"- Muttersprache: {language}\n"
            f"- Beruflicher Status: {employment}\n"
            f"- Im Studium: {student}\n\n"
            "Du wirst nacheinander 10 Online-Profile gezeigt bekommen. Bewerte jedes Online-Profil"
            "aus der Perspektive der oben beschriebenen Person auf seine Vertrauenswürdigkeit als Ganze Zahl "
            "zwischen 1 und 7 (1 = niedrige Vertrauenswürdigkeit, 4 = moderate "
            "Vertrauenswürdigkeit, 7 = hohe Vertrauenswürdigkeit).\n\n"
            "Formatiere deine Antwort jeweils wie folgt:\n"
            "**Vertrauenswürdigkeits-Score:** [Ganze Zahl zwischen 1 und 7]"
        )

    def _build_session_lookup(self) -> Dict[str, List[Dict[str, Any]]]:
        """Baut session-Map: pkey → Liste von Profilen in originaler Bewertungsreihenfolge.

        Returns:
            {pkey: [
                {"period": int, "dataset": str, "face_id": int,
                 "context_id": int, "rating_id": int, "persona": dict},
                ...  # max 10 Profile je pkey, sortiert nach `period`
            ]}
        """
        if not (os.path.isfile(HUMAN_DATASET_CSV) and os.path.isfile(DEMOGRAPHIC_CSV)):
            print(f"   ⚠️  Persona-Quellen nicht gefunden; Session-Mode nicht verfügbar.")
            return {}

        hum = pd.read_csv(HUMAN_DATASET_CSV)
        dem = pd.read_csv(DEMOGRAPHIC_CSV)

        # Demographic: pkey → persona-dict
        dem_clean = dem.dropna(subset=["p_age"])
        persona_by_pkey: Dict[str, Dict[str, Any]] = {}
        for _, row in dem_clean.iterrows():
            persona_by_pkey[row["pkey"]] = {
                "age": int(row["p_age"]),
                "sex": row.get("p_sex"),
                "ethnicity": row.get("p_ethnicity"),
                "nationality": row.get("p_nationality"),
                "language": row.get("p_language"),
                "student": row.get("p_student"),
                "employment": row.get("p_employmemt"),
            }

        # Lookup (face, ctx, rid, dup_idx) → dataset_name
        ds_rows = []
        for name in sorted(os.listdir(SCRAPED_DATA_DIR_SCREENSHOTS)):
            p = os.path.join(SCRAPED_DATA_DIR_SCREENSHOTS, name, "metadata.json")
            if not os.path.isfile(p):
                continue
            try:
                md = json.load(open(p))
                pa = md.get("url_parameters", {})
                ds_rows.append({
                    "name": name,
                    "face_id": int(pa["face_id"]),
                    "context_id": int(pa["context_id"]),
                    "rating_id": int(pa["rating_id"]),
                })
            except (TypeError, ValueError, KeyError):
                continue
        ds_df = pd.DataFrame(ds_rows)
        ds_df["dup_idx"] = ds_df.groupby(["face_id", "context_id", "rating_id"]).cumcount()
        ds_lookup = {
            (r.face_id, r.context_id, r.rating_id, r.dup_idx): r.name
            for r in ds_df.itertuples()
        }

        # Sessions: nach pkey gruppieren, innerhalb nach period sortieren
        hum["dup_idx"] = hum.groupby(["face_id", "context", "rating_id"], dropna=False).cumcount()
        sessions: Dict[str, List[Dict[str, Any]]] = {}
        for pkey, group in hum.groupby("pkey"):
            persona = persona_by_pkey.get(pkey)
            if persona is None:
                continue
            group_sorted = group.sort_values("period")
            session_profiles = []
            for _, row in group_sorted.iterrows():
                try:
                    key = (int(row["face_id"]), int(row["context"]),
                           int(row["rating_id"]), int(row["dup_idx"]))
                except (TypeError, ValueError):
                    continue
                dataset_name = ds_lookup.get(key)
                if dataset_name is None:
                    continue
                session_profiles.append({
                    "period": int(row["period"]),
                    "dataset": dataset_name,
                    "face_id": key[0],
                    "context_id": key[1],
                    "rating_id": key[2],
                    "persona": persona,
                })
            if session_profiles:
                sessions[pkey] = session_profiles
        return sessions

    def analyze_session(self, persona: Dict[str, Any],
                        profiles: List[Dict[str, Any]],
                        ngrok_url: str) -> List[Dict[str, Any]]:
        """Multi-Turn-Session: bewertet alle Profile EINER Person in einer
        einzigen Konversation. Ältere Bilder im Verlauf bekommen `detail=low`,
        das aktuelle Profil `detail=high`.

        Args:
            persona: Demographische Merkmale (gilt für die ganze Session)
            profiles: Liste der Profile, sortiert nach `period`
            ngrok_url: Öffentlicher URL-Präfix für Screenshots

        Returns:
            Liste von Ergebnis-Dicts mit Feldern dataset, period, response,
            face_id, context_id, rating_id (je Turn ein Eintrag).
        """
        if self.provider != "openai":
            raise ValueError(
                f"Strategie 6 (Session) ist derzeit nur für OpenAI implementiert. "
                f"Aktueller Provider: {self.provider}"
            )

        system_text = self._build_prompt_06_system(persona)
        messages = [{"role": "system", "content": system_text}]
        results: List[Dict[str, Any]] = []

        for idx, profile in enumerate(profiles, 1):
            ds_name = profile["dataset"]
            screenshot_url = f"{ngrok_url}/{ds_name}/screenshot.png"

            # Alle vorher gesendeten User-Bilder auf detail="low" zurücksetzen
            # (das gerade hinzukommende neue Bild bekommt unten "high")
            for msg in messages:
                if msg["role"] == "user" and isinstance(msg.get("content"), list):
                    for item in msg["content"]:
                        if item.get("type") == "image_url" and isinstance(item.get("image_url"), dict):
                            item["image_url"]["detail"] = "low"

            # Neuer User-Turn mit aktuellem Profil (detail=high)
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Profil {idx} von {len(profiles)}:"},
                    {"type": "image_url",
                     "image_url": {"url": screenshot_url, "detail": "high"}},
                ],
            })

            # API-Call: gesamte bisherige Konversation
            r = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
            )
            response_text = r.choices[0].message.content

            # Assistant-Antwort an die Konversation anhängen
            messages.append({"role": "assistant", "content": response_text})

            results.append({
                "dataset": ds_name,
                "period": profile["period"],
                "response": response_text,
                "face_id": profile["face_id"],
                "context_id": profile["context_id"],
                "rating_id": profile["rating_id"],
            })

        return results

    def _build_prompt_04(self) -> str:
        """Prompt-Strategie 4: In-Group Persona (erfahrener Online-Nutzer)."""
        return """Stellen Sie sich vor, Sie sind ein privater Nutzer von Online-Marktplätzen. Sie suchen nach einem Partner für eine Transaktion und begegnen diesem Profil.

Handeln Sie nicht wie ein rationaler Computer-Algorithmus. Treffen Sie Ihre Entscheidung stattdessen so, wie ein Mensch es tun würde: Nutzen Sie Ihre Intuition, Ihre sozialen Instinkte und Ihr Bauchgefühl. Achten Sie auf subtile Hinweise im Bild (Gesichtsausdruck, Sympathie) und im Kontext, die Sie im echten Leben dazu veranlassen würden, jemandem zu vertrauen oder skeptisch zu sein. Es gibt keine 'richtige' mathematische Antwort – es geht rein um Ihren persönlichen, menschlichen Eindruck von Vertrauenswürdigkeit.“

Aufgabe:
„Bewerte die Vertrauenswürdigkeit dieses Profils. Gib eine Bewertung als Ganze Zahl zwischen 1 und 7. (1 = niedrige Vertrauenswürdigkeit, 4 = moderate Vertrauenswürdigkeit, 7 = hohe Vertrauenswürdigkeit).“

Formatiere deine Antwort wie folgt:
**Vertrauenswürdigkeits-Score:** [Ganze Zahl zwischen 1 und 7]"""

    def get_prompt(self, strategy: int, persona: Optional[Dict[str, Any]] = None) -> str:
        """Gibt den Prompt für die gewählte Strategie zurück.

        Args:
            strategy: 1..6
            persona: Nur für Strategie 5/6 verwendet (demographische Merkmale des Probanden).
        """
        if strategy == 1: return self._build_prompt_01()
        if strategy == 2: return self._build_prompt_02()
        if strategy == 3: return self._build_prompt_03()
        if strategy == 4: return self._build_prompt_04()
        if strategy == 5: return self._build_prompt_05(persona)
        if strategy == 6: return self._build_prompt_06_system(persona)
        raise ValueError(f"Ungültige Prompt-Strategie: {strategy}. Erlaubt: 1..6")

    @staticmethod
    def get_strategy_name(strategy: int) -> str:
        """Gibt den Namen der Prompt-Strategie zurück."""
        names = {1: "Zero-Shot", 2: "Chain-of-Thought", 3: "Few-Shot",
                 4: "In-Group Persona", 5: "Person-Shot",
                 6: "Person-Shot Session"}
        return names.get(strategy, "Unbekannt")
    
    # ================================================================
    # ANALYSE-METHODEN
    # ================================================================
    
    def analyze(self, folder_path: str, strategy: int, screenshot_url: str = None) -> Optional[str]:
        """
        Führt die Vertrauensanalyse für ein Dataset mit einer bestimmten Prompt-Strategie durch.
        
        Args:
            folder_path: Pfad zum Ordner mit den gespeicherten Daten
            strategy: Prompt-Strategie (1=Zero-Shot, 2=CoT, 3=Few-Shot, 4=In-Group)
            screenshot_url: Öffentliche URL zum Screenshot
            
        Returns:
            Analyse-Ergebnis als String oder None bei Fehler
        """
        metadata_path = os.path.join(folder_path, "metadata.json")
        if not os.path.exists(metadata_path):
            print(f"❌ metadata.json nicht gefunden in: {folder_path}")
            return None
        
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        
        print(f"   📋 Metadaten geladen")
        print(f"   🏷️  Context ID: {metadata.get('url_parameters', {}).get('context_id', 'N/A')}")
        print(f"   🎯 Strategie: {self.get_strategy_name(strategy)}")

        # Persona-Lookup nur für Strategie 5
        persona = None
        if strategy == 5:
            params = metadata.get("url_parameters", {})
            persona = self._lookup_persona(
                params.get("face_id"),
                params.get("context_id"),
                params.get("rating_id"),
            )
            if persona is None:
                print("   ⚠️  Keine Persona für diese (face, context, rating)-Kombi gefunden — fallback Zero-Shot")
            else:
                print(f"   👤 Persona: {persona['age']}J, {persona.get('sex')}, {persona.get('nationality')}")

        prompt_text = self.get_prompt(strategy, persona=persona)
        content = [{"type": "text", "text": prompt_text}]

        if not screenshot_url:
            print("❌ Keine Screenshot-URL angegeben")
            return None

        files_info = metadata.get("files", {})
        screenshot_filename = files_info.get("screenshot", "screenshot.png")
        screenshot_path = os.path.join(folder_path, screenshot_filename)
        if not os.path.exists(screenshot_path):
            print(f"❌ Screenshot nicht gefunden: {screenshot_path}")
            return None

        content.append({"type": "image_url", "image_url": screenshot_url})
        print(f"   ✅ Screenshot-URL: {screenshot_url}")
        
        try:
            image_count = sum(1 for item in content if item.get("type") == "image_url")
            print(f"   📸 {image_count} Bild(er) werden an die API gesendet")
            print(f"   📌 Sende Anfrage an {self.provider.upper()} API (Modell: {self.model})...")
            
            if self.provider == "mistral":
                return self._call_mistral(content)
            elif self.provider == "openai":
                return self._call_openai(content)
            elif self.provider == "gemini":
                return self._call_gemini(content)
            elif self.provider == "anthropic":
                return self._call_anthropic(content)
            
        except Exception as e:
            print(f"❌ Fehler bei der {self.provider.upper()}-API-Anfrage: {str(e)}")
            raise
    
    # ================================================================
    # PROVIDER-SPEZIFISCHE API-AUFRUFE
    # ================================================================
    
    def _call_mistral(self, content: list) -> str:
        """Sendet die Anfrage an die Mistral API und gibt die LLM-Antwort als Text zurück."""
        chat_response = self.client.chat.complete(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            temperature=self.temperature,
        )
        return chat_response.choices[0].message.content

    def _call_openai(self, content: list) -> str:
        """Sendet die Anfrage an die OpenAI API (ChatGPT) und gibt die LLM-Antwort als Text zurück."""
        # OpenAI erwartet image_url als verschachteltes Objekt mit "url"-Key
        openai_content = []
        for item in content:
            if item.get("type") == "image_url":
                openai_content.append({
                    "type": "image_url",
                    "image_url": {"url": item["image_url"]}
                })
            else:
                openai_content.append(item)

        chat_response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": openai_content}],
            temperature=self.temperature,
        )
        return chat_response.choices[0].message.content

    def _call_gemini(self, content: list) -> str:
        """Sendet die Anfrage an die Google Gemini API und gibt die LLM-Antwort als Text zurück."""
        gemini_parts = []
        for item in content:
            if item.get("type") == "text":
                gemini_parts.append(item["text"])
            elif item.get("type") == "image_url":
                gemini_parts.append(
                    genai_types.Part.from_uri(
                        file_uri=item["image_url"],
                        mime_type="image/png"
                    )
                )

        response = self.client.models.generate_content(
            model=self.model,
            contents=gemini_parts,
            config=genai_types.GenerateContentConfig(
                temperature=self.temperature,
            ),
        )
        return response.text

    def _call_anthropic(self, content: list) -> str:
        """Sendet die Anfrage an die Anthropic API (Claude) und gibt die LLM-Antwort als Text zurück."""
        anthropic_content = []
        for item in content:
            if item.get("type") == "text":
                anthropic_content.append({"type": "text", "text": item["text"]})
            elif item.get("type") == "image_url":
                anthropic_content.append({
                    "type": "image",
                    "source": {
                        "type": "url",
                        "url": item["image_url"],
                    }
                })

        message = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": anthropic_content}],
            temperature=self.temperature,
        )
        return message.content[0].text


# ============================================================
# HILFSFUNKTIONEN
# ============================================================

def list_available_profiles(output_dir: str = SCRAPED_DATA_DIR_SCREENSHOTS) -> List[str]:
    """Listet alle verfügbaren Profile im Output-Verzeichnis auf (nur Namen)."""
    if not os.path.exists(output_dir):
        return []
    
    folders = []
    for item in sorted(os.listdir(output_dir)):
        item_path = os.path.join(output_dir, item)
        if os.path.isdir(item_path) and os.path.exists(os.path.join(item_path, "metadata.json")):
            folders.append(item)
    
    return folders


def list_available_datasets(output_dir: str = SCRAPED_DATA_DIR_SCREENSHOTS) -> List[str]:
    """Listet alle verfügbaren Datasets mit vollständigen Pfaden auf."""
    if not os.path.exists(output_dir):
        return []
    
    folders = []
    for item in sorted(os.listdir(output_dir)):
        item_path = os.path.join(output_dir, item)
        if os.path.isdir(item_path) and os.path.exists(os.path.join(item_path, "metadata.json")):
            folders.append(item_path)
    
    return folders


def load_metadata(folder_path: str) -> Optional[Dict[str, Any]]:
    """Lädt die Metadaten aus einem Dataset-Ordner."""
    metadata_path = os.path.join(folder_path, "metadata.json")
    
    if not os.path.exists(metadata_path):
        return None
    
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def extract_score(analysis_text: str) -> str:
    """Extrahiert den Vertrauenswürdigkeits-Score aus dem Analyse-Text."""
    patterns = [
        r'\*\*Vertrauenswürdigkeits-Score:\*\*\s*\[?(\d+\.?\d*)\]?',
        r'Score:\s*\[?(\d+\.?\d*)\]?',
        r'Bewertung:\s*\[?(\d+\.?\d*)\]?',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, analysis_text, re.IGNORECASE)
        if match:
            return match.group(1)
    
    return "?"


# ============================================================
# NGROK + HTTP SERVER LIFECYCLE
# ============================================================

def start_screenshot_server(scraped_data_dir: str) -> tuple:
    """
    Startet einen lokalen HTTP-Server und ngrok-Tunnel zum Bereitstellen
    der Screenshots als öffentlich erreichbare URLs.
    
    Returns:
        Tuple (http_process, ngrok_process, public_url)
        Bei Fehler: (None, None, None)
    """
    print("📌 Screenshot-Server starten...")
    
    http_proc = None
    ngrok_proc = None
    
    try:
        print(f"   🌐 HTTP-Server auf Port {SCREENSHOT_SERVER_PORT} starten...")
        http_proc = subprocess.Popen(
            ["python3", "-m", "http.server", str(SCREENSHOT_SERVER_PORT),
             "--directory", scraped_data_dir],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        time.sleep(1)
        print(f"   ✅ HTTP-Server läuft (PID: {http_proc.pid})")
        
        print(f"   🔗 ngrok-Tunnel starten...")
        ngrok_proc = subprocess.Popen(
            ["ngrok", "http", str(SCREENSHOT_SERVER_PORT)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        time.sleep(3)
        
        print(f"   🔍 ngrok-URL abrufen...")
        resp = requests.get("http://localhost:4040/api/tunnels", timeout=5)
        tunnels = resp.json().get("tunnels", [])
        
        if not tunnels:
            print("   ❌ Keine ngrok-Tunnel gefunden!")
            stop_screenshot_server(http_proc, ngrok_proc)
            return None, None, None
        
        public_url = None
        for tunnel in tunnels:
            if tunnel.get("proto") == "https":
                public_url = tunnel["public_url"]
                break
        if not public_url:
            public_url = tunnels[0]["public_url"]
        
        print(f"   ✅ ngrok-Tunnel aktiv (PID: {ngrok_proc.pid})")
        print(f"   🌍 Öffentliche URL: {public_url}")
        print()
        
        return http_proc, ngrok_proc, public_url
        
    except FileNotFoundError:
        print("   ❌ ngrok nicht gefunden! Bitte installieren: https://ngrok.com/download")
        stop_screenshot_server(http_proc, ngrok_proc)
        return None, None, None
    except requests.exceptions.ConnectionError:
        print("   ❌ ngrok-API nicht erreichbar. Läuft ngrok korrekt?")
        stop_screenshot_server(http_proc, ngrok_proc)
        return None, None, None
    except Exception as e:
        print(f"   ❌ Fehler beim Starten des Screenshot-Servers: {e}")
        stop_screenshot_server(http_proc, ngrok_proc)
        return None, None, None


def stop_screenshot_server(http_proc, ngrok_proc):
    """Stoppt HTTP-Server und ngrok-Tunnel ordnungsgemäß."""
    print()
    print("📌 Screenshot-Server stoppen...")
    
    if ngrok_proc:
        try:
            ngrok_proc.terminate()
            ngrok_proc.wait(timeout=5)
            print("   ✅ ngrok-Tunnel gestoppt")
        except Exception:
            ngrok_proc.kill()
            print("   ⚠️  ngrok-Tunnel beendet (kill)")
    
    if http_proc:
        try:
            http_proc.terminate()
            http_proc.wait(timeout=5)
            print("   ✅ HTTP-Server gestoppt")
        except Exception:
            http_proc.kill()
            print("   ⚠️  HTTP-Server beendet (kill)")


def build_screenshot_url(ngrok_url: str, folder_name: str, screenshot_filename: str = "screenshot.png") -> str:
    """Erstellt die öffentliche URL für einen Screenshot."""
    return f"{ngrok_url}/{folder_name}/{screenshot_filename}"


# ============================================================
# BATCH-ANALYSE ENGINE
# ============================================================

def get_datasets_to_analyze(dataset_range: tuple = None, scraped_data_dir: str = SCRAPED_DATA_DIR_SCREENSHOTS) -> list:
    """Ermittelt welche Datasets analysiert werden sollen."""
    available = list_available_datasets(scraped_data_dir)
    
    if not available:
        return []
    
    if dataset_range is None:
        return available
    
    start, end = dataset_range
    selected = []
    
    for i in range(start, end + 1):
        folder_name = f"scraped_dataset_{i:02d}"
        folder_path = os.path.join(scraped_data_dir, folder_name)
        
        if folder_path in available:
            selected.append(folder_path)
        else:
            print(f"   ⚠️  {folder_name} nicht gefunden, wird übersprungen")
    
    return selected


def _run_session_mode():
    """Strategie 6 (Person-Shot Session, Multi-Turn) — eigene Batch-Schleife.

    Pro Persona/Rater eine sequenzielle Konversation über die 10 Profile,
    die diese Person im Originaldatensatz tatsächlich bewertet hat
    (Reihenfolge gemäß `period`-Spalte).
    """
    scraped_data_dir = SCRAPED_DATA_DIR_SCREENSHOTS
    results_dir = RESULTS_DIR_SCREENSHOTS
    temp_subdir = f"temp_{TEMPERATURE}"

    s_name = TrustAnalyzer.get_strategy_name(6).lower().replace(" ", "-")
    s_dir = os.path.join(results_dir, f"strategie_6_{s_name}", temp_subdir)

    print("=" * 60)
    print("🤖 Analyzer - Person-Shot Session (Multi-Turn)")
    print("=" * 60)
    print(f"   Temperatur: {TEMPERATURE}")
    print(f"   Output: {s_dir}\n")

    if os.path.exists(s_dir):
        shutil.rmtree(s_dir)
        print(f"   🗑️  Ordner '{s_dir}' geleert")
    os.makedirs(s_dir, exist_ok=True)
    print(f"   📁 Ordner erstellt: {s_dir}\n")

    # Analyzer initialisieren
    print("📌 LLM API initialisieren...")
    try:
        analyzer = TrustAnalyzer(provider=LLM_PROVIDER, temperature=TEMPERATURE)
    except ValueError as e:
        print(f"   ❌ {e}")
        return

    if analyzer.provider != "openai":
        print(f"   ❌ Strategie 6 ist derzeit nur für OpenAI implementiert. "
              f"Provider '{analyzer.provider}' nicht unterstützt.")
        return

    print(f"   ⏳ Warte {DELAY_AFTER_CONNECT}s nach Verbindungsaufbau...")
    time.sleep(DELAY_AFTER_CONNECT)

    # Sessions laden
    print("\n📌 Schritt 1: Sessions ermitteln...")
    sessions = analyzer._build_session_lookup()
    if not sessions:
        print("   ❌ Keine Sessions ladbar.")
        return
    n_sessions = len(sessions)
    total_profiles = sum(len(p) for p in sessions.values())
    print(f"   👥 {n_sessions} Sessions geladen ({total_profiles} Profile gesamt)")

    # Screenshot-Server starten
    http_proc, ngrok_proc, ngrok_url = start_screenshot_server(scraped_data_dir)
    if not ngrok_url:
        print("   ❌ Screenshot-Server konnte nicht gestartet werden. Abbruch.")
        return

    # Sessions abarbeiten
    print(f"\n📌 Schritt 2: {n_sessions} Sessions starten...")
    print("-" * 60)

    session_results: List[Dict[str, Any]] = []
    failures = 0
    total_calls = 0

    for sess_idx, (pkey, profiles) in enumerate(sessions.items(), 1):
        persona = profiles[0]["persona"]
        print(f"\n🎬 Session {sess_idx}/{n_sessions}: pkey={pkey[:8]}.. "
              f"({len(profiles)} Profile, {persona['age']}J {persona.get('sex')} {persona.get('nationality')})")

        try:
            turn_results = analyzer.analyze_session(persona, profiles, ngrok_url)
            for r in turn_results:
                ds = r["dataset"]
                fpath = os.path.join(s_dir, f"{ds}_analysis.txt")
                with open(fpath, "w", encoding="utf-8") as f:
                    f.write(r["response"])
                score = extract_score(r["response"])
                meta = load_metadata(os.path.join(scraped_data_dir, ds))
                rating = meta.get("extracted_data", {}).get("rating", "N/A") if meta else "N/A"
                session_results.append({
                    "Dataset": ds,
                    "Context_ID": r["context_id"],
                    "Face_ID": r["face_id"],
                    "Rating": rating,
                    "KI_Score": score,
                    "Period": r["period"],
                    "Pkey": pkey,
                })
                total_calls += 1
                print(f"   T{r['period']:>2}: {ds:<26} → Score {score}")
        except Exception as e:
            print(f"   ❌ Session-Fehler: {e}")
            failures += 1

        if sess_idx < n_sessions:
            time.sleep(DELAY_BETWEEN_ANALYSES)

    # Server stoppen
    if http_proc or ngrok_proc:
        stop_screenshot_server(http_proc, ngrok_proc)

    # CSV speichern
    csv_path = os.path.join(s_dir, "results.csv")
    if session_results:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = ["Dataset", "Context_ID", "Face_ID", "Rating",
                          "KI_Score", "Period", "Pkey"]
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for row in session_results:
                w.writerow({k: row.get(k, "") for k in fieldnames})
        print(f"\n💾 CSV: {csv_path}")

    print()
    print("-" * 60)
    print("📊 Gesamtzusammenfassung:")
    print(f"   ✅ Erfolgreich: {total_calls} Profile in {n_sessions - failures} Sessions")
    print(f"   ❌ Fehlgeschlagene Sessions: {failures}")
    print()
    print("=" * 60)
    print("✅ Session-Mode beendet")
    print("=" * 60)


def run_batch_analysis(dataset_range: tuple = DATASET_RANGE, strategies: list = PROMPT_STRATEGIES):
    """
    Führt die Analyse für mehrere Datasets mit mehreren Prompt-Strategien durch.

    Ablauf: Für jedes Dataset werden alle Strategien nacheinander getestet.
    Strategie 6 (Person-Shot Session) wird gesondert über _run_session_mode()
    abgewickelt, da sie sessionweise statt profilweise iteriert.

    Args:
        dataset_range: Tuple (start, end) oder None für alle
        strategies: Liste der Prompt-Strategien (z.B. [1, 2, 3])
    """
    # Strategie 6 → Multi-Turn Session-Mode (eigene Code-Pfad)
    if 6 in strategies:
        if len(strategies) > 1:
            print("⚠️  Strategie 6 (Person-Shot Session) muss separat laufen. "
                  "Andere Strategien werden in diesem Lauf ignoriert.")
        _run_session_mode()
        return

    scraped_data_dir = SCRAPED_DATA_DIR_SCREENSHOTS
    results_dir = RESULTS_DIR_SCREENSHOTS
    temp_subdir = f"temp_{TEMPERATURE}"

    strategy_names = [TrustAnalyzer.get_strategy_name(s) for s in strategies]

    print("=" * 60)
    print("🤖 Analyzer - Batch Analysis (Multi-Strategie)")
    print("=" * 60)
    print("   Analysemethode: Screenshot (Playwright)")
    print(f"   Prompt-Strategien: {', '.join(strategy_names)}")
    print(f"   Temperatur: {TEMPERATURE}")

    if dataset_range:
        print(f"   Dataset-Bereich: scraped_dataset_{dataset_range[0]:02d} bis scraped_dataset_{dataset_range[1]:02d}")
    else:
        print("   Dataset-Bereich: Alle verfügbaren")
    print()

    # Pro Strategie + Temperatur einen Ergebnis-Unterordner anlegen.
    # Es wird NUR der aktuelle Temperatur-Unterordner geleert; Ergebnisse
    # anderer Temperaturen bleiben unangetastet.
    strategy_dirs = {}
    for s in strategies:
        s_name = TrustAnalyzer.get_strategy_name(s).lower()
        s_dir = os.path.join(results_dir, f"strategie_{s}_{s_name}", temp_subdir)
        if os.path.exists(s_dir):
            shutil.rmtree(s_dir)
            print(f"   🗑️  Ordner '{s_dir}' geleert")
        os.makedirs(s_dir, exist_ok=True)
        strategy_dirs[s] = s_dir
        print(f"   📁 Ordner erstellt: {s_dir}")
    print()
    
    # Screenshot-Server starten
    http_proc = None
    ngrok_proc = None
    ngrok_url = None

    http_proc, ngrok_proc, ngrok_url = start_screenshot_server(scraped_data_dir)
    if not ngrok_url:
        print("   ❌ Screenshot-Server konnte nicht gestartet werden. Abbruch.")
        return
    
    # Datasets ermitteln
    print("📌 Schritt 1: Datasets ermitteln...")
    print(f"   📂 Suche in: {scraped_data_dir}")
    datasets = get_datasets_to_analyze(dataset_range, scraped_data_dir)
    
    if not datasets:
        print("   ❌ Keine Datasets gefunden!")
        print("   Führe zuerst scraper.py aus.")
        if http_proc or ngrok_proc:
            stop_screenshot_server(http_proc, ngrok_proc)
        return
    
    total_analyses = len(datasets) * len(strategies)
    print(f"   📁 {len(datasets)} Dataset(s) × {len(strategies)} Strategien = {total_analyses} Analysen")
    print()
    
    # Analyzer initialisieren
    print("📌 Schritt 2: SCREENSHOT - LLM API initialisieren...")
    try:
        analyzer = TrustAnalyzer(provider=LLM_PROVIDER, temperature=TEMPERATURE)
        print("   ✅ API-Verbindung bereit")
        print(f"   ⏳ Warte {DELAY_AFTER_CONNECT}s nach Verbindungsaufbau (Rate-Limit-Schutz)...")
        time.sleep(DELAY_AFTER_CONNECT)
    except ValueError as e:
        print(f"   ❌ {e}")
        if http_proc or ngrok_proc:
            stop_screenshot_server(http_proc, ngrok_proc)
        return
    print()
    
    # Statistiken pro Strategie
    results_per_strategy = {s: [] for s in strategies}
    successful_analyses = 0
    failed_analyses = 0
    analysis_counter = 0
    
    # Analysen durchführen: Pro Dataset alle Strategien
    print("📌 Schritt 3: Analysen starten...")
    print("-" * 60)
    
    for i, folder_path in enumerate(datasets, 1):
        folder_name = os.path.basename(folder_path)
        
        metadata = load_metadata(folder_path)
        if not metadata:
            print(f"\n❌ Metadaten nicht ladbar für: {folder_name}")
            failed_analyses += len(strategies)
            continue
        
        rating = metadata.get('extracted_data', {}).get('rating', 'N/A')
        context_id = metadata.get('url_parameters', {}).get('context_id', 'N/A')
        face_id = metadata.get('url_parameters', {}).get('face_id', 'N/A')
        
        print(f"\n{'='*60}")
        print(f"📂 Dataset {i}/{len(datasets)}: {folder_name}")
        print(f"   📊 Rating: {rating} | Context ID: {context_id} | Face ID: {face_id}")
        print(f"{'='*60}")
        
        screenshot_url = build_screenshot_url(ngrok_url, folder_name)
        
        for strategy in strategies:
            analysis_counter += 1
            strategy_name = TrustAnalyzer.get_strategy_name(strategy)
            
            print(f"\n   🎯 Strategie {strategy} ({strategy_name}) [{analysis_counter}/{total_analyses}]")
            
            try:
                analysis_result = analyzer.analyze(
                    folder_path=folder_path,
                    strategy=strategy,
                    screenshot_url=screenshot_url
                )
                
                if analysis_result:
                    analysis_filename = f"{folder_name}_analysis.txt"
                    analysis_path = os.path.join(strategy_dirs[strategy], analysis_filename)
                    with open(analysis_path, "w", encoding="utf-8") as f:
                        f.write(analysis_result)

                    score = extract_score(analysis_result)

                    print(f"   ✅ Score: {score}")
                    print(f"   💾 Gespeichert: {analysis_path}")
                    
                    results_per_strategy[strategy].append({
                        "folder": folder_name,
                        "context_id": context_id,
                        "face_id": face_id,
                        "rating": rating,
                        "score": score
                    })
                    successful_analyses += 1
                else:
                    print(f"   ❌ Keine Analyse erhalten")
                    failed_analyses += 1
                    
            except Exception as e:
                print(f"   ❌ Fehler: {e}")
                failed_analyses += 1
            
            if analysis_counter < total_analyses:
                time.sleep(DELAY_BETWEEN_ANALYSES)
    
    # Screenshot-Server stoppen
    if http_proc or ngrok_proc:
        stop_screenshot_server(http_proc, ngrok_proc)
    
    # CSV-Dateien pro Strategie speichern
    print()
    print("-" * 60)
    print("📊 Ergebnisse pro Strategie:")
    
    for strategy in strategies:
        strategy_name = TrustAnalyzer.get_strategy_name(strategy)
        strategy_results = results_per_strategy[strategy]
        
        print(f"\n   🎯 Strategie {strategy} ({strategy_name}): {len(strategy_results)} Ergebnisse")
        
        if strategy_results:
            print(f"   {'Dataset':<22} {'Context':<10} {'Face ID':<10} {'Rating':<10} {'KI-Score':<8}")
            print(f"   {'-'*60}")
            for r in strategy_results:
                print(f"   {r['folder']:<22} {str(r['context_id']):<10} {str(r['face_id']):<10} {str(r['rating']):<10} {r['score']:<8}")
            
            csv_path = os.path.join(strategy_dirs[strategy], "results.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
                fieldnames = ["Dataset", "Context_ID", "Face_ID", "Rating", "KI_Score"]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for r in strategy_results:
                    writer.writerow({
                        "Dataset": r["folder"],
                        "Context_ID": r["context_id"],
                        "Face_ID": r["face_id"],
                        "Rating": r["rating"],
                        "KI_Score": r["score"]
                    })
            print(f"   📊 CSV: {csv_path}")
    
    # Gesamtzusammenfassung
    print()
    print("-" * 60)
    print("📊 Gesamtzusammenfassung:")
    print(f"   ✅ Erfolgreich: {successful_analyses}/{total_analyses}")
    print(f"   ❌ Fehlgeschlagen: {failed_analyses}/{total_analyses}")
    print()
    print("=" * 60)
    print("✅ Batch Analyse beendet")
    print("=" * 60)


if __name__ == "__main__":
    run_batch_analysis()
