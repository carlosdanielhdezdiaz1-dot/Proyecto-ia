"""Permite ejecutar ``python -m segmentacion`` con PYTHONPATH=src."""

from segmentacion.pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
