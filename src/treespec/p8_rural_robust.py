"""prompt8 — apply prompt5's Amendment 5 peer-relative standardisation (p5_robust.py) to the
rural database, redirected the same way as p8_rural_db.py (p5_robust.main() also overwrites
output/euc_sample/euc_canopy.parquet unconditionally — same landmine, same fix: monkey-patch OUT).

Usage: python -m treespec.p8_rural_robust
"""
from treespec import p5_robust

RURAL_OUT = "output/euc_sample_rural"

assert p5_robust.OUT == "output/euc_sample", f"unexpected p5_robust.OUT={p5_robust.OUT!r}"
p5_robust.OUT = RURAL_OUT
print(f"p5_robust.OUT redirected: output/euc_sample -> {RURAL_OUT}")
p5_robust.main()
