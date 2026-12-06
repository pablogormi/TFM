"""Ejecutamos todas las comprobaciones, cada una en su proceso, y resumimos su código de salida.

Ejecución: python codigo/xai/tests/run_all.py
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ["check_doctests.py", "check_mapping.py", "check_methods.py", "check_real_dataset.py", "check_review_regressions.py"]

codes = {}
for script in SCRIPTS:
    print(f"\n##### {script}", flush=True)
    codes[script] = subprocess.run([sys.executable, str(HERE / script)], cwd=HERE).returncode
print("\n##### RESUMEN")
for script, code in codes.items():
    print(f"{'PASS' if code == 0 else 'FAIL'} {script} (exit {code})")
sys.exit(0 if all(code == 0 for code in codes.values()) else 1)
