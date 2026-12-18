#!/usr/bin/env python
"""Idempotently append (or replace) the §11 section at the end of the delivery README."""
import sys
from pathlib import Path

readme = Path(sys.argv[1])
section = Path(sys.argv[2]).read_text()
text = readme.read_text()
marker = "\n## 11. arm4 · pour + fold"
i = text.find(marker)
if i >= 0:
    text = text[:i].rstrip("\n") + "\n"
readme.write_text(text.rstrip("\n") + "\n" + section)
print(f"README {readme} now {len(readme.read_text().splitlines())} lines (marker found: {i>=0})")
