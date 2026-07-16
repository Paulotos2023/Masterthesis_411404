"""
Trust-Analysis Scraper
======================
Scraping-Modul: Web-Scraping und lokale Speicherung der Profildaten.

Dieses Skript:
1. Liest die vorgenerierten URLs aus dem Ordner "random_urls"
2. Scrapt die Profile per Screenshot-Methode (Playwright)
3. Speichert jeden Scrape in einem eigenen Ordner (scraped_dataset_01, ...)

Voraussetzung:
    Zuerst url_generator.py ausführen, um URLs zu generieren!

Konfiguration:
    Screenshot-basiertes Scraping ist standardmäßig aktiviert

Verwendung:
    python3 scraper.py

Autor: Masterarbeit Projekt
Datum: Februar 2026
"""

import os
import json
import shutil
import time
from datetime import datetime
from typing import Optional, Dict, Any


# ============================================================
# KONFIGURATION
# ============================================================
RANDOM_URLS_DIR = "random_urls"

SCRAPED_DATA_DIR_SCREENSHOTS = "scraped_data_screenshots"

DELAY_BETWEEN_SCRAPES = 0  # Sekunden Pause zwischen Scrapes
# ============================================================


class ScreenshotScraper:
    """
    Klasse für das Screenshot-basierte Scraping mit Playwright.
    Erstellt Screenshots von Webseiten für die KI-Analyse.
    """
    
    def __init__(self, headless: bool = True):
        self.headless = headless
        self._playwright = None
        self._browser = None
    
    def __enter__(self):
        from playwright.sync_api import sync_playwright
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=self.headless)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._browser:
            self._browser.close()
        if self._playwright:
            self._playwright.stop()
    
    def take_screenshot(self, url: str, wait_time: int = 2000) -> Optional[tuple]:
        """Erstellt einen Screenshot einer Webseite und extrahiert das Rating."""
        if not self._browser:
            print("❌ Browser nicht gestartet. Nutze 'with ScreenshotScraper() as scraper:'")
            return None
        
        try:
            page = self._browser.new_page()
            page.set_viewport_size({"width": 1280, "height": 800})
            
            print(f"   🌐 Lade Seite: {url}")
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(wait_time)
            
            screenshot = page.screenshot(full_page=False, type="png")
            print(f"   📸 Screenshot erstellt ({len(screenshot)} bytes)")
            
            rating = None
            try:
                rating_element = page.query_selector("div[style*='border:0px solid orange'] b")
                if rating_element:
                    rating = rating_element.inner_text().strip()
                    print(f"   🎯 Rating extrahiert: {rating}")
            except Exception:
                pass
            
            page.close()
            return screenshot, rating
            
        except Exception as e:
            print(f"❌ Fehler beim Screenshot: {e}")
            return None
    
    def scrape_with_screenshot(self, url: str) -> Optional[Dict[str, Any]]:
        """Scrapt eine Seite mit Screenshot."""
        result = self.take_screenshot(url)
        if result:
            screenshot_data, rating = result
            return {
                "screenshot_data": screenshot_data,
                "screenshot_extension": ".png",
                "url": url,
                "rating": rating
            }
        return None


# ============================================================
# SPEICHER-FUNKTIONEN
# ============================================================
def save_screenshot_data(screenshot_data: Dict[str, Any], url_data: Dict[str, Any], 
                         output_dir: str = "scraped_data_screenshots", folder_name: str = None) -> str:
    """Speichert Screenshot + Metadaten lokal."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if folder_name is None:
        folder_name = f"screenshot_{url_data['face_id']}_{url_data['rating_id']}_{timestamp}"
    
    folder_path = os.path.join(output_dir, folder_name)
    os.makedirs(folder_path, exist_ok=True)
    
    if screenshot_data.get("screenshot_data"):
        extension = screenshot_data.get("screenshot_extension", ".png")
        screenshot_path = os.path.join(folder_path, f"screenshot{extension}")
        with open(screenshot_path, "wb") as f:
            f.write(screenshot_data["screenshot_data"])
        print(f"   💾 Screenshot gespeichert: {screenshot_path}")
    
    metadata = {
        "timestamp": timestamp,
        "folder_name": folder_name,
        "scrape_method": "screenshot",
        "url_parameters": {
            "url": url_data.get("url"),
            "face_id": url_data.get("face_id"),
            "rating_id": url_data.get("rating_id"),
            "context_id": url_data.get("context_id")
        },
        "extracted_data": {
            "rating": screenshot_data.get("rating")
        },
        "files": {
            "screenshot": f"screenshot{screenshot_data.get('screenshot_extension', '.png')}"
        }
    }
    
    metadata_path = os.path.join(folder_path, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"   💾 Metadaten gespeichert: {metadata_path}")
    
    return folder_path


# ============================================================
# BATCH-SCRAPING ENGINE
# ============================================================

def load_urls_from_folder(urls_dir: str = RANDOM_URLS_DIR) -> list:
    """Lädt alle URL-Dateien aus dem random_urls Ordner."""
    if not os.path.exists(urls_dir):
        print(f"   ❌ Ordner '{urls_dir}' nicht gefunden!")
        print(f"   Führe zuerst url_generator.py aus.")
        return []
    
    url_files = sorted([f for f in os.listdir(urls_dir) if f.endswith(".json")])
    
    if not url_files:
        print(f"   ❌ Keine URL-Dateien in '{urls_dir}' gefunden!")
        print(f"   Führe zuerst url_generator.py aus.")
        return []
    
    urls = []
    for filename in url_files:
        filepath = os.path.join(urls_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            url_data = json.load(f)
            urls.append(url_data)
    
    return urls


def clear_scraped_data_folder(output_dir: str):
    """Löscht alle Inhalte im angegebenen Ordner und erstellt ihn neu."""
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
        print(f"   🗑️  Ordner '{output_dir}' geleert")
    os.makedirs(output_dir, exist_ok=True)
    print(f"   📁 Ordner '{output_dir}' erstellt")


def run_batch_scraping():
    """
    Führt Screenshot-Scraping für alle URLs im random_urls Ordner durch.
    """
    output_dir = SCRAPED_DATA_DIR_SCREENSHOTS
    
    print("=" * 60)
    print("🚀 Scraper - Batch Scraping")
    print("=" * 60)
    print("   Scraping-Methode: Screenshot (Playwright)")
    print()
    
    # 1. URLs laden
    print("📌 Schritt 1: URLs laden...")
    urls = load_urls_from_folder()
    if not urls:
        return
    print(f"   ✅ {len(urls)} URL(s) geladen aus '{RANDOM_URLS_DIR}'")
    print()
    
    # 2. Output-Ordner vorbereiten
    print("📌 Schritt 2: Scraped Data Ordner vorbereiten...")
    clear_scraped_data_folder(output_dir)
    print()
    
    successful_scrapes = 0
    failed_scrapes = 0
    num_scrapes = len(urls)
    
    # 3. Scrapes durchführen
    print("📌 Schritt 3: Scraping starten...")
    print("-" * 60)
    with ScreenshotScraper(headless=True) as scraper:
        for i, url_data in enumerate(urls, 1):
            dataset_folder = f"scraped_dataset_{i:02d}"
            print(f"\n🔄 Scrape {i}/{num_scrapes}: {dataset_folder}")
            
            try:
                print(f"   URL: {url_data['url']}")
                print(f"   Context ID: {url_data['context_id']}")
                
                screenshot_result = scraper.scrape_with_screenshot(url_data['url'])
                
                if screenshot_result:
                    folder_path = save_screenshot_data(
                        screenshot_result, url_data,
                        output_dir=output_dir, folder_name=dataset_folder
                    )
                    print(f"   ✅ Gespeichert in: {folder_path}")
                    successful_scrapes += 1
                else:
                    print(f"   ❌ Screenshot fehlgeschlagen")
                    failed_scrapes += 1
            except Exception as e:
                print(f"   ❌ Fehler: {e}")
                failed_scrapes += 1
            
            if i < num_scrapes:
                time.sleep(DELAY_BETWEEN_SCRAPES)
    
    # 4. Zusammenfassung
    print()
    print("-" * 60)
    print("📊 Zusammenfassung:")
    print(f"   ✅ Erfolgreich: {successful_scrapes}/{num_scrapes}")
    print(f"   ❌ Fehlgeschlagen: {failed_scrapes}/{num_scrapes}")
    print()
    print(f"📁 Alle Daten gespeichert in: {output_dir}/")
    print()
    print("📋 Nächster Schritt: Führe analyzer.py aus, um die Daten zu analysieren")
    print()
    print("=" * 60)
    print("✅ Batch Scraping beendet")
    print("=" * 60)


if __name__ == "__main__":
    run_batch_scraping()
