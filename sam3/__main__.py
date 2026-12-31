"""Allow python -m sam3."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
