"""Die Lampe der MaxiBox: ein Adafruit Flora NeoPixel V2.

Plus an 3,3 V (Pin 17), Minus an GND (Pin 20), Dateneingang an GPIO10 / MOSI (Pin 19).
Ein NeoPixel braucht ein genau getaktetes Signal; auf dem Pi 5 kommt es über SPI.

Test auf dem Pi:  ~/maxibox/venv/bin/python ~/maxibox/pi/lamp.py
"""
import time

SPI_HZ = 6_400_000
ONE, ZERO = 0xFC, 0xC0  # ein SPI-Byte pro Datenbit: langer bzw. kurzer Puls
COLOR = (80, 50, 10)  # warmes Gelb (Rot, Grün, Blau), je 0-255


def encode(red: int, green: int, blue: int) -> list:
    """SPI-Bytes für eine Farbe; der NeoPixel erwartet Grün, Rot, Blau."""
    bits = [ONE if value & mask else ZERO
            for value in (green, red, blue)
            for mask in (128, 64, 32, 16, 8, 4, 2, 1)]
    return [0] * 64 + bits + [0] * 256  # Nullen davor und danach: Übernahme-Pause


class Lamp:
    """Fehlt SPI, meldet die Lampe das einmal; die Box antwortet trotzdem."""

    def __init__(self) -> None:
        try:
            import spidev

            self.spi = spidev.SpiDev()
            self.spi.open(0, 0)
            self.spi.max_speed_hz = SPI_HZ
        except (ImportError, OSError) as e:
            print(f"灯用不了（SPI 打开了吗？sudo raspi-config nonint do_spi 0）：{e}", flush=True)
            self.spi = None
        self.off()

    def _show(self, color: tuple) -> None:
        if self.spi:
            self.spi.xfer2(encode(*color))

    def on(self) -> None:
        self._show(COLOR)

    def off(self) -> None:
        self._show((0, 0, 0))


if __name__ == "__main__":
    lamp = Lamp()
    for _ in range(3):
        lamp.on()
        time.sleep(1)
        lamp.off()
        time.sleep(1)
