#!/usr/bin/env python
"""Cut the final-evaluation tail out of a trainer console log.

The trainer prints thousands of per-batch lines and ends with

    best validation Prec@1 <val> at epoch <e>
    final evaluation on the 10k test images:
    Test: [0/79] ...
    ...
     * Prec@1 <test>
    RESULT arch=... seed=... test_err=...

Keeping only that tail gives final_evaluation.txt, the same artefact the
ResNet-20 run in this repository shipped.

    python scripts/extract_final_eval.py logs/resnet56_seed0.console.log out.txt
"""
import sys

MARKERS = (
    'best validation Prec@1',
    'RESULT arch=',
)


def extract(text):
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if any(m in line for m in MARKERS):
            start = i
            break
    if start is None:
        return 'no final evaluation found\n'
    return '\n'.join(lines[start:]).rstrip() + '\n'


def read_any(path):
    """Console logs arrive as UTF-8 (pwsh) or UTF-16LE (Tee-Object under 5.1)."""
    raw = open(path, 'rb').read()
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        return raw.decode('utf-16')
    for enc in ('utf-8-sig', 'utf-8', 'gbk'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode('latin-1')


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    text = read_any(sys.argv[1])
    tail = extract(text)
    with open(sys.argv[2], 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(tail)
    print('wrote {} ({} lines)'.format(sys.argv[2], tail.count('\n')))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
