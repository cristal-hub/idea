# -*- coding: utf-8 -*-
"""Запуск автотестов Stage 8 (ТЗ п.9):

    py -3.11 STAGE8_STRUCTURAL_ENTRY_RESEARCH/run_tests.py

Тесты синтетические: заранее известный правильный ответ; данные Stage 6
не требуются. Долгие расчёты при импорте не запускаются."""
from __future__ import annotations

import os
import sys
import time
import traceback

STAGE8_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, STAGE8_DIR)
sys.path.insert(0, os.path.join(STAGE8_DIR, "tests"))

import test_stage8  # noqa: E402

LOGS = os.path.join(STAGE8_DIR, "logs")


def main() -> int:
    os.makedirs(LOGS, exist_ok=True)
    lines = []
    passed = failed = skipped = 0
    t0 = time.time()
    print("=== STAGE 8 TESTS ===", flush=True)
    tests = [(name, fn) for name, fn in sorted(
        vars(test_stage8).items()) if name.startswith("test_")
        and callable(fn)]
    for name, fn in tests:
        ts = time.strftime("%H:%M:%S")
        try:
            fn()
            passed += 1
            line = f"[{ts}] PASS {name}"
        except AssertionError as e:
            failed += 1
            line = f"[{ts}] FAIL {name}: {e}"
        except Exception as e:  # noqa: BLE001
            failed += 1
            line = (f"[{ts}] ERROR {name}: {type(e).__name__}: {e}\n"
                    + traceback.format_exc())
        print(line, flush=True)
        lines.append(line)
    dt = time.time() - t0
    summary = (f"--- {passed} passed, {failed} failed, {skipped} skipped "
               f"in {dt:.1f}s ---")
    print(summary, flush=True)
    lines.append(summary)
    with open(os.path.join(LOGS, "tests.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
