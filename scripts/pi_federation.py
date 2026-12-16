"""Device-in-the-loop federation with a Raspberry Pi 5 as the device. Runs scripts/phone_federation.py unchanged (Addendum 16 protocol); only the
output folder differs: results/device_federation_pi/ instead of results/device_federation/. The Pi runs scripts/phone_client.py (PI_KIT/pi_client.py
is the same file). Descriptive: no hypothesis.
Usage: python3 -I scripts/pi_federation.py --phone-ip <pi-ip> --dataset iot23 --defense fedavg --attack none --seed 480"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phone_federation as PF  # noqa: E402

PF.OUT = ROOT / "results" / "device_federation_pi"

if __name__ == "__main__":
    PF.main()
