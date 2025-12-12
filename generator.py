import pandas as pd
import asyncio
import aiohttp
import json
import os
import re
import random
from tqdm.asyncio import tqdm_asyncio  # zur Anzeige des Fortschritts


# KONFIGURATION LADEN
def load_config(path="config.json"):
    """
    Lädt die Programmeinstellungen aus einer JSON-Datei.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)



# TEXT BEREINIGEN
def clean_description(text):
    """
    Entfernt unerwünschte Zeichen und Leerzeichen aus der Beschreibung.
    """
    text = re.sub(r"[\*\#_]", "", text)
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# VORLAGE FÜR API LADEN
def load_prompt_template(file_path):
    """
    Lädt die Vorlage für die API-Anfrage.
    Wenn die Datei fehlt, wird eine Standardvorlage verwendet.
    """
    if not file_path or not os.path.exists(file_path):
        print("prompt.txt nicht gefunden – Standardvorlage wird verwendet.")
        return "Erstellen Sie eine vollständige, professionelle Beschreibung für das Produkt: {title}."
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


# API AUFRUF
async def call_api_async(title, api_url, api_key, prompt_template, semaphore,
                         model_name, temperature, max_tokens, test_mode):
    """
    Ruft asynchron die Produktbeschreibung über die API ab.
    Unterstützt Testmodus, Fehlerbehandlung und Begrenzung paralleler Anfragen.
    """
    if test_mode:
        await asyncio.sleep(0.1)  # Verzögerung simulieren
        return f"Testbeschreibung für Produkt: {title}."

    prompt = prompt_template.format(title=title)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "Sie sind ein professioneller Texter für Produktbeschreibungen."},
            {"role": "user", "content": prompt}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    async with semaphore:  # Limit für parallele Anfragen
        for attempt in range(3):  # bis zu drei Versuche bei Fehlern
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(api_url, json=payload, headers=headers, timeout=60) as resp:
                        if resp.status == 429:  # Rate-Limit
                            retry_after = int(resp.headers.get("Retry-After", 30))
                            print(f"⚠ Rate Limit – '{title}' wartet {retry_after} Sek.")
                            await asyncio.sleep(retry_after)
                            continue
                        resp.raise_for_status()
                        data = await resp.json()

                        # Standard-Format
                        if "choices" in data and data["choices"]:
                            return clean_description(data["choices"][0]["message"]["content"])
                        if "output" in data:
                            return clean_description(data["output"])
                        return "Unbekannte API-Antwort."

            except Exception as e:
                print(f"Fehler für '{title}' (Versuch {attempt+1}/3): {e}")
                await asyncio.sleep(2 ** attempt)

        return "API-Fehler – Beschreibung konnte nicht erstellt werden."


# HAUPTPROZESS
async def process_all_async(config):
    """
    Hauptfunktion:
    - Lädt die Produktliste aus Excel
    - Teilt sie in Batches
    - Generiert Beschreibungen über die API
    - Speichert die Ergebnisse in Excel
    """
    # Einstellungen
    input_file = config["files"]["input"]
    output_file = config["files"]["output"]
    prompt_file = config["files"]["prompt_template"]
    batch_size = config["processing"]["batch_size"]
    pause_between_batches = config["processing"]["pause_between_batches"]
    parallel_requests = config["processing"]["parallel_requests"]
    test_mode = config["processing"]["test_mode"]
    api_url = config["api"]["url"]
    api_key = config["api"]["key"]
    model_name = config["model"]["name"]
    temperature = config["model"]["temperature"]
    max_tokens = config["model"]["max_tokens"]
    save_intermediate = config["logging"]["save_intermediate"]

    # Excel-Datei mit Produkten laden
    df = pd.read_excel(input_file, header=None)
    df = df[[0, 2]]  # nur benötigte Spalten: SKU und Titel
    df.columns = ["sku", "title"]
    print(f"Produkte geladen: {len(df)}")

    prompt_template = load_prompt_template(prompt_file)
    semaphore = asyncio.Semaphore(parallel_requests)  # Limit paralleler Anfragen

    results = []
    total_batches = (len(df) + batch_size - 1) // batch_size

    # Batches verarbeiten
    for batch_index in range(total_batches):
        start = batch_index * batch_size
        end = start + batch_size
        batch = df.iloc[start:end]
        print(f"\nVerarbeitung Batch {batch_index + 1}/{total_batches} – {len(batch)} Produkte")

        # Aufgaben für API-Aufruf erstellen
        tasks = [
            call_api_async(
                row["title"], api_url, api_key,
                prompt_template, semaphore,
                model_name, temperature, max_tokens,
                test_mode
            )
            for _, row in batch.iterrows()
        ]

        # Aufgaben parallel ausführen und Fortschritt anzeigen
        descriptions = await tqdm_asyncio.gather(*tasks)

        # Ergebnisse speichern
        for (idx, row), desc in zip(batch.iterrows(), descriptions):
            results.append({"sku": row["sku"], "title": row["title"], "description": desc})

        # Zwischenspeicherung
        if save_intermediate:
            pd.DataFrame(results).to_excel(output_file, index=False, engine="openpyxl")
            print("Zwischendatei gespeichert.")

        # Pause zwischen Batches
        if batch_index < total_batches - 1:
            print(f"Pause {pause_between_batches} Sek...")
            await asyncio.sleep(pause_between_batches)
        await asyncio.sleep(random.uniform(1, 2))  # kleine zufällige Pause

    # Endgültige Speicherung
    pd.DataFrame(results).to_excel(output_file, index=False, engine="openpyxl")
    print(f"\nFertig! Ergebnis gespeichert: {output_file}")


# PROGRAMM STARTEN

def main():
    config = load_config("config.json")  # Einstellungen laden
    asyncio.run(process_all_async(config))  # Verarbeitung starten


if __name__ == "__main__":
    main()
