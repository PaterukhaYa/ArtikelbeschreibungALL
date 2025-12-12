import pandas as pd
import asyncio
import aiohttp
import json
import os
import re
import random
from tqdm.asyncio import tqdm_asyncio  # Anzeige des Fortschritts bei asynchronen Tasks



# KONFIGURATION LADEN

def load_config(path="config.json", private_path="config_private.json"):
    """
    Lädt die Programmeinstellungen aus zwei JSON-Dateien:
    - config.json: öffentliche Einstellungen
    - config_private.json: geheime Einstellungen, z.B. API-Key
    """
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(private_path, "r", encoding="utf-8") as f:
        private = json.load(f)
    # API-Key aus der privaten Datei übernehmen
    config["api"]["key"] = private["api_key"]
    return config



# TEXT BEREINIGEN

def clean_description(text):
    """
    Entfernt unerwünschte Zeichen aus der Produktbeschreibung:
    - Sonderzeichen (*, #, _)
    - Referenzen wie [1], [2]
    - Mehrfache Leerzeichen werden zu einem Leerzeichen
    """
    text = re.sub(r"[\*\#_]", "", text)
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()



# VORLAGE FÜR API LADEN

def load_prompt_template(file_path):
    """
    Lädt die Textvorlage (Prompt) für die API.
    Wenn keine Datei gefunden wird, wird eine Standardvorlage verwendet.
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
    Führt einen asynchronen API-Aufruf aus, um eine Produktbeschreibung zu generieren.
    - title: Produktname
    - api_url: API-Endpunkt
    - api_key: Authentifizierung
    - prompt_template: Textvorlage
    - semaphore: Begrenzung paralleler Anfragen
    - model_name, temperature, max_tokens: Modellparameter
    - test_mode: wenn True, wird keine echte API aufgerufen
    """
    if test_mode:
        # Simulierter Testlauf ohne API-Aufruf
        await asyncio.sleep(0.1)
        return f"Testbeschreibung für Produkt: {title}."

    # Prompt für die API erzeugen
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

    # Semaphore zur Begrenzung paralleler API-Aufrufe
    async with semaphore:
        for attempt in range(3):  # max. 3 Versuche bei Fehler
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(api_url, json=payload, headers=headers, timeout=60) as resp:
                        if resp.status == 429:
                            # Rate-Limit erreicht – warten und erneut versuchen
                            retry_after = int(resp.headers.get("Retry-After", 30))
                            print(f"⚠ Rate Limit – '{title}' wartet {retry_after} Sek.")
                            await asyncio.sleep(retry_after)
                            continue
                        resp.raise_for_status()
                        data = await resp.json()

                        # Ergebnis aus der API extrahieren
                        if "choices" in data and data["choices"]:
                            return clean_description(data["choices"][0]["message"]["content"])
                        if "output" in data:
                            return clean_description(data["output"])
                        return "Unbekannte API-Antwort."

            except Exception as e:
                # Fehlerbehandlung und exponentielles Backoff
                print(f"Fehler für '{title}' (Versuch {attempt+1}/3): {e}")
                await asyncio.sleep(2 ** attempt)

        return "API-Fehler – Beschreibung konnte nicht erstellt werden."



# HAUPTPROZESS

async def process_all_async(config):
    """
    Hauptfunktion:
    - Lädt Excel-Datei mit Produkten
    - Generiert für jedes Produkt eine Beschreibung
    - Speichert die Ergebnisse in einer Excel-Datei
    """
    # Einstellungen aus config laden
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

    # Excel-Datei laden und Spalten auswählen
    df = pd.read_excel(input_file, header=None)
    df = df[[0, 2]]
    df.columns = ["sku", "title"]
    print(f"Produkte geladen: {len(df)}")

    prompt_template = load_prompt_template(prompt_file)
    semaphore = asyncio.Semaphore(parallel_requests)

    results = []
    total_batches = (len(df) + batch_size - 1) // batch_size

    for batch_index in range(total_batches):
        start = batch_index * batch_size
        end = start + batch_size
        batch = df.iloc[start:end]
        print(f"\nVerarbeitung Batch {batch_index + 1}/{total_batches} – {len(batch)} Produkte")

        # Asynchrone Tasks für alle Produkte im Batch erstellen
        tasks = [
            call_api_async(
                row["title"], api_url, api_key,
                prompt_template, semaphore,
                model_name, temperature, max_tokens,
                test_mode
            )
            for _, row in batch.iterrows()
        ]

        # Tasks parallel ausführen und Fortschritt anzeigen
        descriptions = await tqdm_asyncio.gather(*tasks)

        # Ergebnisse speichern
        for (idx, row), desc in zip(batch.iterrows(), descriptions):
            results.append({"sku": row["sku"], "title": row["title"], "description": desc})

        # Zwischenspeicherung nach jedem Batch
        if save_intermediate:
            pd.DataFrame(results).to_excel(output_file, index=False, engine="openpyxl")
            print("Zwischendatei gespeichert.")

        # Pause zwischen Batches
        if batch_index < total_batches - 1:
            print(f"Pause {pause_between_batches} Sek...")
            await asyncio.sleep(pause_between_batches)
        await asyncio.sleep(random.uniform(1, 2))  # kleine Zufallspause

    # Endergebnis speichern
    pd.DataFrame(results).to_excel(output_file, index=False, engine="openpyxl")
    print(f"\nFertig! Ergebnis gespeichert: {output_file}")



# PROGRAMM STARTEN

def main():
    """
    Programmstart:
    - Konfiguration laden
    - Asynchronen Hauptprozess starten
    """
    config = load_config()  # Lädt config.json + config_private.json
    asyncio.run(process_all_async(config))


if __name__ == "__main__":
    main()
