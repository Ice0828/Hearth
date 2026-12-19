#!/usr/bin/env python3
"""Compare raw float32 dumps from whisper-poc --dump PREFIX.

whisper-poc writes:
  PREFIX.embd_enc.f32   [n_ctx, n_state] encoder output
  PREFIX.logits0.f32    [n_vocab] logits after the 4-token prompt prefill
Usage: compare_dumps.py REF_PREFIX OTHER_PREFIX [MORE_PREFIX ...]
"""
import math
import struct
import sys


def load(path):
    with open(path, 'rb') as f:
        data = f.read()
    return struct.unpack('<%df' % (len(data) // 4), data)


def compare(a, b):
    n = len(a)
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    diff = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    ta = max(range(n), key=lambda i: a[i])
    tb = max(range(n), key=lambda i: b[i])
    return {
        'n': n,
        'cos': dot / (na * nb),
        'rel_l2': diff / na,
        'max_abs': max(abs(x - y) for x, y in zip(a, b)),
        'ref_rms': na / math.sqrt(n),
        'other_rms': nb / math.sqrt(n),
        'argmax_ref': ta,
        'argmax_other': tb,
        'argmax_match': ta == tb,
    }


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ref = sys.argv[1]
    for other in sys.argv[2:]:
        for kind in ('embd_enc', 'logits0'):
            a = load('%s.%s.f32' % (ref, kind))
            b = load('%s.%s.f32' % (other, kind))
            if len(a) != len(b):
                sys.exit('size mismatch %s %s: %d vs %d' % (ref, other, len(a), len(b)))
            m = compare(a, b)
            print('%-28s vs %-28s %-8s n=%d cos=%.6f relL2=%.5f maxabs=%.4f rms=%.4f/%.4f argmax=%d/%d match=%s'
                  % (ref, other, kind, m['n'], m['cos'], m['rel_l2'], m['max_abs'],
                     m['ref_rms'], m['other_rms'], m['argmax_ref'], m['argmax_other'],
                     m['argmax_match']))


if __name__ == '__main__':
    main()
