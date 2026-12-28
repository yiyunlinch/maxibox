# MaxiBox auf dem Raspberry Pi

Der Pi ist die Box: Das Backend (`main.py`) und das Knopf-Programm laufen direkt darauf.
Render wird nicht mehr gebraucht. Aufbau: Raspberry Pi 5, USB-Mikrofon, USB-Lautsprecher,
ein Knopf zwischen GPIO17 (Pin 11) und GND (Pin 9) und als Lampe ein Adafruit Flora
NeoPixel V2.

| Teil | Anschluss | Pi |
|---|---|---|
| Knopf | Klemme 23 | Pin 11 (GPIO17) |
| Knopf | Klemme 24 | Pin 9 (GND) |
| NeoPixel | + (rot) | Pin 17 (3,3 V) |
| NeoPixel | − (schwarz) | Pin 20 (GND) |
| NeoPixel | Dateneingang, Pfeil zur LED (orange) | Pin 19 (GPIO10, MOSI) |

Die Klemmen 11/12 am Knopf sind ein Öffner und bleiben frei.

Pins: Liegt der Pi mit den USB-Buchsen nach rechts, ist die untere Reihe der Stiftleiste
von links nach rechts Pin 1, 3, 5, …, 19 und die obere Reihe Pin 2, 4, 6, …, 20.
Pin 17 ist also der 9. und Pin 19 der 10. Stift unten von links, Pin 20 der 10. oben.

Lampe testen: `sudo systemctl stop maxibox-box`, dann
`~/maxibox/venv/bin/python ~/maxibox/pi/lamp.py` (blinkt dreimal).

## Einrichten (einmalig)

Auf dem Pi, zum Beispiel per SSH von einem anderen Computer:

```bash
sudo apt install -y git
git clone https://github.com/yiyunlinch/maxibox.git ~/maxibox
bash ~/maxibox/pi/setup.sh
```

Das Skript
1. installiert die Pakete,
2. sucht USB-Mikrofon und -Lautsprecher,
3. macht einen Aufnahme-Test,
4. richtet die Python-Umgebung ein (`venv/`),
5. fragt nach `GROQ_API_KEY` und `OPENAI_API_KEY` (nur in `~/maxibox/.env` auf dem Pi gespeichert),
6. startet Backend (`maxibox`) und Knopf-Programm (`maxibox-box`) als Dienste, auch nach jedem Neustart.

## Benutzen

Knopf gedrückt halten: Ein kurzer Ton kommt, die Lampe leuchtet und die Box hört zu. Pausen
beim Sprechen sind kein Problem. Zum Schluss loslassen: Die Antwort kommt, und wenn sie
fertig abgespielt ist, geht die Lampe aus. Länger als 30 Sekunden hört die Box nicht zu (`MAX_SECONDS` in `.env`).
Nach 5 Minuten Pause beginnt ein neues Gespräch. Die Elternseite ist im gleichen WLAN unter
`http://<IP des Pi>:8000` erreichbar.

Ohne Knopf testen: `sudo systemctl stop maxibox-box`, dann
`~/maxibox/venv/bin/python ~/maxibox/pi/talk.py` (Enter drücken, sprechen, nochmals Enter).

## Nützlich

- Schlüssel oder Modell ändern: `nano ~/maxibox/.env`, danach `sudo systemctl restart maxibox`
- Sprachmodell: OpenAI `gpt-6-luna` (Standard, `OPENAI_MODEL`). Für Claude `LLM_PROVIDER=anthropic`
  und `ANTHROPIC_API_KEY` setzen (Modell über `CLAUDE_MODEL`, Standard `claude-sonnet-5`).
- Logs: `journalctl -u maxibox-box -f` (Knopf) und `journalctl -u maxibox -f` (Backend)
- Aktualisieren: `cd ~/maxibox && git pull && sudo systemctl restart maxibox maxibox-box`
