"""Compile bounded research tasks to BTEC frames (never to host instructions)."""
import argparse
import itertools
import json
from pathlib import Path
import struct


def frame(lut, a, b, c, dst, *, route=0, mask=65535, signature=0):
    word = 0
    for value, width in ((lut, 8), (a, 4), (b, 4), (c, 4), (route, 8),
                         (dst, 4), (mask, 16), (signature, 16)):
        if not isinstance(value, int) or not 0 <= value < 1 << width:
            raise ValueError(f"field does not fit {width} bits")
        word = word << width | value
    return struct.pack("<Q", word)


def q8_program(length):
    if not 1 <= length <= 12:
        raise ValueError("Q8 lowering supports lengths 1..12")
    # q=(-1)^s i^x j^y. For left multiplication by i (t=0) or j (t=1):
    # s' = s XOR x XOR (y AND t), x' = x XOR NOT t, y' = y XOR t.
    code = bytearray()
    for t in range(4, 4 + length):
        code.extend(frame(0x78, 2, 1, t, 2))
        code.extend(frame(0x3c, 2, 0, 0, 2))
        code.extend(frame(0xc3, 0, t, t, 0))
        code.extend(frame(0x3c, 1, t, t, 1))
    return bytes(code)


def decision_table(pattern):
    """LocalAGI's >=0.5 decisions in lexicographic binary-feature order."""
    import numpy as np
    from das_agi.spectral import SpectralLearner

    n = pattern["n"]
    if type(n) is not int or not 1 <= n <= 8:
        raise ValueError("pattern must have 1..8 binary features")
    model = SpectralLearner()
    model.n, model.bias = n, float(pattern["bias"])
    model.weights = {int(k): float(v) for k, v in pattern["weights"].items()}
    if any(not 0 <= k < 2**n for k in model.weights):
        raise ValueError("spectral basis index outside input width")
    X = np.array(list(itertools.product((0, 1), repeat=n)))
    scores = model.predict(X)
    if not np.isfinite(scores).all():
        raise ValueError("cannot lower non-finite scores")
    return scores >= 0.5


def compile_pattern(pattern):
    """Exactly preserve LocalAGI's >=0.5 label, not its floating-point score."""
    table = decision_table(pattern)
    n = pattern["n"]
    code = bytearray()

    def lower(table, pos, dst, scratch):
        width = n - pos
        if width <= 3:
            pins = (list(range(pos, n)) + [0, 0])[:3]
            lut = sum(int(table[i >> (3-width)]) << i for i in range(8))
            code.extend(frame(lut, *pins, dst))
            return
        mid = len(table) // 2
        if table[:mid] == table[mid:]:
            lower(table[:mid], pos+1, dst, scratch)
        else:
            lower(table[:mid], pos+1, dst, scratch+1)
            lower(table[mid:], pos+1, scratch, scratch+1)
            code.extend(frame(0xca, pos, scratch, dst, dst))

    lower(table.tolist(), 0, n, n+1)
    return bytes(code)


def pack_planes(rows, offset=0):
    """At most 256 rows per tape. Slot offset+j, bit k is feature j of row k."""
    if not rows or not rows[0] or not 0 <= offset <= 16-len(rows[0]):
        raise ValueError("invalid input dimensions")
    width = len(rows[0])
    out = bytearray()
    for i in range(0, len(rows), 256):
        slots = [0] * 16
        for lane, row in enumerate(rows[i:i+256]):
            if len(row) != width or any(v not in (0, 1) for v in row):
                raise ValueError("expected rectangular binary inputs")
            for j, v in enumerate(row):
                slots[offset+j] |= int(v) << lane
        out.extend(b"".join(s.to_bytes(32, "little") for s in slots))
    return bytes(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    q = commands.add_parser("q8", help="emit a Q8 program and all binary words of a given length")
    q.add_argument("length", type=int)
    q.add_argument("program", type=Path)
    q.add_argument("input", type=Path)
    p = commands.add_parser("pattern", help="compile a single LocalAGI pattern JSON object")
    p.add_argument("pattern", type=Path)
    p.add_argument("program", type=Path)
    args = cli.parse_args()
    if args.command == "q8":
        code = q8_program(args.length)
        args.input.write_bytes(pack_planes(list(itertools.product((0, 1), repeat=args.length)), 4))
    else:
        code = compile_pattern(json.loads(args.pattern.read_text(encoding="utf-8")))
    args.program.write_bytes(code)


if __name__ == "__main__":
    main()
