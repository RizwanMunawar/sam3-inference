"""Allow python -m sam3 for compatibility with the existing import namespace."""

from sam3_inference.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
