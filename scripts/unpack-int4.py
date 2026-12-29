#!/usr/bin/env python3
"""Expand a Micro 4-bit .mlb file to a new .nfw file, ready to use in the filter."""

import argparse
import math
import struct
from pathlib import Path

_HEADER = struct.Struct("<4sHH")
_WIDTHS = (32, 64, 128)


def _half_values(data, offset, count):
    end = offset + count * 2
    if end > len(data):
        raise ValueError("Truncated MLB1 data")
    vals = struct.unpack_from(f"<{count}e", data, offset)
    if not all(math.isfinite(x) for x in vals):
        raise ValueError("Non-finite MLB1 value")
    return vals, end


def unpack(data: bytes) -> bytes:
    """Return exact packed NFW bytes for a supported rank-zero MLB1 payload."""
    if len(data) < _HEADER.size:
        raise ValueError("Truncated MLB1 header")
    magic, width, rank = _HEADER.unpack_from(data)
    if magic != b"MLB1" or width not in _WIDTHS or rank != 0:
        raise ValueError("Unsupported MLB1 format (expected rank zero)")

    offset = _HEADER.size
    params = {}

    def half_param(name, count):
        nonlocal offset
        params[name], offset = _half_values(data, offset, count)

    half_param("embed.weight", width * 80)
    half_param("embed.bias", width)

    def int4_matrix(name, rows, cols):
        nonlocal offset
        end = offset + rows * cols // 2
        if end > len(data):
            raise ValueError("Truncated MLB1 int4 matrix")
        raw = data[offset:end]
        offset = end
        q = []
        for byte in raw:
            for nibble in (byte & 15, byte >> 4):
                if nibble == 8:
                    raise ValueError("Invalid int4 value")
                q.append(nibble - 16 if nibble >= 8 else nibble)
        scales, offset = _half_values(data, offset, rows)
        if any(s <= 0 for s in scales):
            raise ValueError("Invalid int4 row scale")
        # A binary16 scale times a signed nibble fits exactly in binary32.
        params[name] = [value * scales[i // cols] for i, value in enumerate(q)]

    for block in ("a", "b"):
        int4_matrix(block + ".weight_ih_l0", 3 * width, width)
        int4_matrix(block + ".weight_hh_l0", 3 * width, width)
        half_param(block + ".bias_ih_l0", 3 * width)
        half_param(block + ".bias_hh_l0", 3 * width)
    half_param("out.weight", 16 * 3 * width)
    half_param("out.bias", 16)
    if offset != len(data):
        raise ValueError("Trailing MLB1 data")

    out = bytearray()

    def layer(name, bias_name, rows, cols, input_scale, gru=False):
        weights = params[name]
        biases = params[bias_name]
        order = range(rows)
        if gru:
            # The stored GRU gates are reset, update, new. Micro reads update first.
            h = rows // 3
            order = list(range(h, 2 * h)) + list(range(h)) + list(range(2 * h, rows))
        # Same row bounds and round-to-even rule as training/net.py.
        limit = (2**31 - 1) // 32768
        quantized = []
        unscales = []
        for r in order:
            row = weights[r * cols:(r + 1) * cols]
            max_abs = max(abs(x) for x in row)
            total = sum(abs(x) for x in row)
            scale = min(32767 / max(max_abs, 1e-8), (limit - 0.5 * cols) / max(total, 1e-8))
            qrow = [round(x * scale) for x in row]
            if max((abs(x) for x in qrow), default=0) > 32767 or sum(abs(x) for x in qrow) > limit:
                raise ValueError("Unsafe fixed-point range")
            quantized.extend(qrow)
            unscales.append(1.0 / (input_scale * scale))
        # NFW stores pairs of input columns for 16 adjacent output rows.
        for r0 in range(0, rows, 16):
            for c0 in range(0, cols, 2):
                for r in range(r0, r0 + 16):
                    i = r * cols + c0
                    out.extend(struct.pack("<hh", quantized[i], quantized[i + 1]))
        for value in unscales:
            out.extend(struct.pack("<f", value))
        for r in order:
            out.extend(struct.pack("<f", biases[r]))

    layer("embed.weight", "embed.bias", width, 80, 4096)
    for block in ("a", "b"):
        for side in ("ih", "hh"):
            layer(block + ".weight_" + side + "_l0", block + ".bias_" + side + "_l0",
                  3 * width, width, 32767, gru=True)
    layer("out.weight", "out.bias", 16, 3 * width, 32767)
    return bytes(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output already exists")
    try:
        result = unpack(args.input.read_bytes())
        with args.output.open("xb") as f:
            f.write(result)
    except (OSError, ValueError, OverflowError, struct.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
