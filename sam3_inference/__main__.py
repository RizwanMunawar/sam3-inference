"""Allow python -m sam3_inference."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
