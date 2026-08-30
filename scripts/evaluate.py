#!/usr/bin/env python3
"""Repository-local wrapper for the pii-evaluate console command."""

from pii_guard.evaluation import main

if __name__ == "__main__":
    raise SystemExit(main())
