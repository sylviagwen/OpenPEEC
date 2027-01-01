"""Allow invoking OpenPEEC via `python -m openpeec ...`."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
