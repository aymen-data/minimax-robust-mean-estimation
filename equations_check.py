"""Read the LaTeX source itself and compare every labelled display in the two languages."""
from pathlib import Path
import re
import sys

def displays(path):
    source = Path(path).read_text(encoding="utf-8")
    blocks = {}
    for match in re.finditer(r"\\begin\{(equation|align)\*?\}(.*?)\\end\{\1\*?\}", source, flags=re.S):
        body = match.group(2)
        labels = re.findall(r"\\label\{(eq:[^}]+)\}", body)
        for label in labels:
            if label in blocks:
                raise ValueError(label)
            body_norm = re.sub(r"\\label\{[^}]+\}", "", body)
            body_norm = re.sub(r"\s+|\\[,;!]|[.,](?=$)", "", body_norm.strip())
            body_norm = body_norm.replace(r"\qquad","").replace(r"\quad","")
            blocks[label] = body_norm
    return blocks

if __name__ == "__main__":
    fr, en = map(displays, sys.argv[1:3])
    mismatches = [key for key in sorted(fr.keys() | en.keys()) if fr.get(key) != en.get(key)]
    if mismatches:
        raise SystemExit("Different labelled displays: " + ", ".join(mismatches))
    print(len(fr), "matching labelled displays per language")
