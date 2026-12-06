"""Этап: models. Тонкая обёртка над единым демо (src/demo)."""
import sys

from src.scripts.app import main

if __name__ == "__main__":
    main(["--stage", "models", *sys.argv[1:]])
