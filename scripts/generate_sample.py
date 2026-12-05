"""Write the bundled sample list: 200 made-up, messy lead records.

Every person, company and address in it is fictional. Company domains end in
".example", a name reserved for documentation, so no real company or mailbox
is ever looked up or contacted.

Usage (from the repository root):

    python scripts/generate_sample.py                  # rewrites data/sample_leads.csv
    python scripts/generate_sample.py my_sample.csv    # writes somewhere else

The same list is written by the command "forge sample".
"""

import sys
from pathlib import Path

# Allow running straight from a clone, without installing the package first
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from engine.sample import SAMPLE_AS_OF, SAMPLE_PATH, write_sample  # noqa: E402


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else SAMPLE_PATH
    # The bundled copy is written as of a fixed date, so the file in the repository does not
    # change every day. Any other copy gets dates counted back from today.
    bundled = target.resolve() == SAMPLE_PATH.resolve()
    written = write_sample(target, as_of=SAMPLE_AS_OF if bundled else None)
    print(f"Wrote the fictional sample list to {written}")


if __name__ == "__main__":
    main()
