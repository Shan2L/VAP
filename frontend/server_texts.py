"""Chinese texts the server can send to a page, one JSON list, as templates."""

import ast
import json
import re
import sys
from pathlib import Path

HAN = re.compile("[\u4e00-\u9fff]")


def texts(source: str) -> list[str]:
    found, inside = [], set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            for part in node.values:
                inside.add(id(part))
            found.append(
                "".join(
                    p.value if isinstance(p, ast.Constant) else "{}"
                    for p in node.values
                )
            )
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in inside:
                found.append(node.value)
    kept = []
    for text in filter(HAN.search, found):
        # Programs that run on the target hold their own messages.
        if text.count("\n") > 5:
            try:
                kept += texts(text)
                continue
            except SyntaxError:
                pass
        kept.append(re.sub(r"%(\.\d)?[sdfr]", "{}", text))
    return kept


if __name__ == "__main__":
    root = Path(sys.argv[1])
    # The report has its own English, and the language of an answer is up to the model.
    skip = {"analysis/report.py"}
    print(
        json.dumps(
            {
                path.relative_to(root).as_posix(): texts(path.read_text("utf-8"))
                for path in sorted(root.rglob("*.py"))
                if HAN.search(path.read_text("utf-8"))
                and path.relative_to(root).as_posix() not in skip
            }
        )
    )
