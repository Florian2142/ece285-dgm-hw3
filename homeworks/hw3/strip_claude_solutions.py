"""Remove every CLAUDE SOLUTION block from hw3 and put the original TODO ``raise`` back.

    uv run python homeworks/hw3/strip_claude_solutions.py          # list the blocks
    uv run python homeworks/hw3/strip_claude_solutions.py --apply  # remove them all

Each block starts with ``# >>> CLAUDE SOLUTION >>>``, then the commented original
``# raise NotImplementedError(...)`` line, and ends with ``# <<< CLAUDE SOLUTION <<<``.
Your own code outside the blocks is not touched. Delete this file when you are done.
"""

import argparse
import re
from pathlib import Path

HW3 = Path(__file__).parent
BLOCK = re.compile(
    r"^(?P<pad>[ ]*)# >>> CLAUDE SOLUTION >>>.*\n"
    r"(?P=pad)# (?P<raise>raise NotImplementedError\(.*\).*)\n"
    r"(?:.*\n)*?"
    r"(?P=pad)# <<< CLAUDE SOLUTION <<<\n",
    re.MULTILINE,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="remove the blocks (else: list)")
    args = parser.parse_args()
    total = 0
    for path in sorted(HW3.rglob("*.py")):
        if path.name == Path(__file__).name:
            continue
        text = path.read_text(encoding="utf-8")
        found = list(BLOCK.finditer(text))
        if not found:
            continue
        total += len(found)
        for m in found:
            print(f"{path.relative_to(HW3)}: {m.group('raise')}")
        if args.apply:
            new = BLOCK.sub(r"\g<pad>\g<raise>\n", text)
            path.write_text(new, encoding="utf-8", newline="\n")
    print(f"{total} block(s) {'removed' if args.apply else 'found (use --apply to remove)'}")


if __name__ == "__main__":
    main()
