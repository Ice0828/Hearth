#!/usr/bin/env python3
"""Convert a whisper.cpp legacy ggml model (.bin, GGML_FILE_MAGIC) to GGUF.

Hearth r5 NPU POC (item 96): GGUF envelope for a minimal Whisper runner built on
the llama.cpp PR #34082 tree (ggml-backend + Hexagon v69 backend).

Only tensor payloads are copied verbatim (F32 / F16 / Q5_0 were verified present
in the two Hearth models); the Whisper hparams, mel filterbank and raw token
strings are stored as GGUF metadata so the runner needs no sidecar files.

Layout of the legacy file (whisper.cpp ggml 0.9.x, ggml-model.c):
  u32 magic = GGML_FILE_MAGIC (0x67676d6c)
  i32 n_vocab, n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer,
      n_text_ctx, n_text_state, n_text_head, n_text_layer, n_mels, ftype
  i32 n_mel, n_fft; f32 filters[n_mel*n_fft]
  i32 n_vocab; for each: u32 len, bytes
  repeat until EOF:
    i32 n_dims, i32 name_len, i32 type; i32 ne[n_dims]; char name[name_len];
    raw tensor payload
"""
import argparse
import mmap
import os
import struct
import sys

GGML_FILE_MAGIC = 0x67676D6C            # 'ggml'
GGUF_MAGIC = 0x46554747                 # 'GGUF'
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# ggml 0.9.x legacy tensor types (only the ones seen in the models are needed,
# but common block sizes/types are listed to fail loudly if something else shows)
GGML_TYPE_SIZES = {
    0:  (1, 4),      # F32
    1:  (1, 2),      # F16
    2:  (32, 18),    # Q4_0
    3:  (32, 20),    # Q4_1
    6:  (32, 22),    # Q5_0
    7:  (32, 24),    # Q5_1
    8:  (32, 34),    # Q8_0
    9:  (32, 36),    # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
}

# GGUF metadata types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_ARRAY = 9

# GGUF tensor ggml types (same enum values as legacy for these three)
GGUF_FTYPE_F32 = 0
GGUF_FTYPE_F16 = 1
GGUF_FTYPE_Q5_0 = 6


class Writer:
    def __init__(self, f):
        self.f = f

    def u32(self, v):
        self.f.write(struct.pack('<I', v))

    def i32(self, v):
        self.f.write(struct.pack('<i', v))

    def u64(self, v):
        self.f.write(struct.pack('<Q', v))

    def f32(self, v):
        self.f.write(struct.pack('<f', v))

    def string(self, s):
        b = s.encode('utf-8') if isinstance(s, str) else s
        self.u64(len(b))
        self.f.write(b)

    def kv_u32(self, key, val):
        self.string(key)
        self.u32(GGUF_TYPE_UINT32)
        self.u32(val)

    def kv_array_u32(self, key, vals):
        self.string(key)
        self.u32(GGUF_TYPE_ARRAY)
        self.u32(GGUF_TYPE_UINT32)
        self.u64(len(vals))
        for v in vals:
            self.u32(v)

    def kv_array_f32(self, key, vals):
        self.string(key)
        self.u32(GGUF_TYPE_ARRAY)
        self.u32(GGUF_TYPE_FLOAT32)
        self.u64(len(vals))
        self.f.write(struct.pack('<%df' % len(vals), *vals))

    def kv_array_u8(self, key, blob):
        self.string(key)
        self.u32(GGUF_TYPE_ARRAY)
        self.u32(0)  # GGUF_TYPE_UINT8
        self.u64(len(blob))
        self.f.write(blob)

    def kv_string(self, key, val):
        self.string(key)
        self.u32(8)  # GGUF_TYPE_STRING
        self.string(val)


def tensor_nbytes(ttype, ne):
    if ttype not in GGML_TYPE_SIZES:
        raise SystemExit('unsupported legacy ggml tensor type %d' % ttype)
    blck, size = GGML_TYPE_SIZES[ttype]
    n = 1
    for d in ne:
        n *= d
    if n % blck != 0:
        raise SystemExit('tensor ne %s not divisible by block size %d' % (ne, blck))
    return n // blck * size


def convert(src_path, dst_path):
    src_size = os.path.getsize(src_path)
    with open(src_path, 'rb') as fs:
        mm = mmap.mmap(fs.fileno(), 0, access=mmap.ACCESS_READ)

        def read(fmt, off):
            return struct.unpack_from(fmt, mm, off)

        off = 0
        magic, = read('<I', off); off += 4
        if magic != GGML_FILE_MAGIC:
            raise SystemExit('not a legacy ggml whisper model (magic=0x%08x)' % magic)
        hp = read('<11i', off); off += 44
        (n_vocab, n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer,
         n_text_ctx, n_text_state, n_text_head, n_text_layer, n_mels, ftype) = hp
        n_mel, n_fft = read('<2i', off); off += 8
        if n_mel != n_mels or n_fft != 201:
            raise SystemExit('unexpected mel filter dims %d x %d (n_mels %d)' % (n_mel, n_fft, n_mels))
        filters = struct.unpack_from('<%df' % (n_mel * n_fft), mm, off)
        off += n_mel * n_fft * 4

        vocab_n, = read('<i', off); off += 4
        if vocab_n < 0 or vocab_n > 200000:
            raise SystemExit('bad vocab count %d' % vocab_n)
        tokens = []
        blob = bytearray()
        for _ in range(vocab_n):
            l, = read('<I', off); off += 4
            if l > 1024:
                raise SystemExit('unsupported token length %d' % l)
            tok = bytes(mm[off:off + l]); off += l
            tokens.append(tok)
            blob += struct.pack('<I', l) + tok

        # scan tensors
        tensors = []
        while off < src_size:
            if src_size - off < 12:
                # trailing alignment padding is fine if all zeros
                if any(mm[off:]):
                    raise SystemExit('trailing garbage at %d' % off)
                break
            n_dims, name_len, ttype = read('<3i', off); off += 12
            if n_dims <= 0 or n_dims > 4 or name_len <= 0 or name_len > 256:
                raise SystemExit('bad tensor header at %d: dims=%d name_len=%d' % (off - 12, n_dims, name_len))
            ne = read('<%di' % n_dims, off); off += 4 * n_dims
            name = bytes(mm[off:off + name_len]).decode('utf-8'); off += name_len
            nb = tensor_nbytes(ttype, ne)
            if off + nb > src_size:
                raise SystemExit('tensor %s overruns file' % name)
            tensors.append((name, ttype, ne, off, nb))
            off += nb
        if off != src_size:
            raise SystemExit('did not consume file exactly: %d / %d' % (off, src_size))
        print('%s: %d tensors, %d bytes payload, vocab %d, n_mels %d, layers %d/%d'
              % (os.path.basename(src_path), len(tensors), sum(t[4] for t in tensors),
                 n_vocab, n_mels, n_audio_layer, n_text_layer), file=sys.stderr)

        # build tensor offsets (each tensor 32-byte aligned)
        data_offset = 0
        tinfo = []
        for name, ttype, ne, src_off, nb in tensors:
            data_offset = (data_offset + GGUF_DEFAULT_ALIGNMENT - 1) // GGUF_DEFAULT_ALIGNMENT * GGUF_DEFAULT_ALIGNMENT
            tinfo.append((name, ttype, ne, src_off, nb, data_offset))
            data_offset += nb
        end_pad = (data_offset + GGUF_DEFAULT_ALIGNMENT - 1) // GGUF_DEFAULT_ALIGNMENT * GGUF_DEFAULT_ALIGNMENT

        kvs = [
            ('general.architecture', 'whisper'),
            ('general.file_type', ftype),
            ('general.alignment', GGUF_DEFAULT_ALIGNMENT),
            ('whisper.n_vocab', n_vocab),
            ('whisper.n_audio_ctx', n_audio_ctx),
            ('whisper.n_audio_state', n_audio_state),
            ('whisper.n_audio_head', n_audio_head),
            ('whisper.n_audio_layer', n_audio_layer),
            ('whisper.n_text_ctx', n_text_ctx),
            ('whisper.n_text_state', n_text_state),
            ('whisper.n_text_head', n_text_head),
            ('whisper.n_text_layer', n_text_layer),
            ('whisper.n_mels', n_mels),
            ('whisper.n_fft', n_fft),
            ('whisper.vocab_from_file', vocab_n),
        ]

        # header size estimate: write into a temp buffer first (metadata is small)
        import io
        buf = io.BytesIO()
        w = Writer(buf)
        w.u32(GGUF_MAGIC)
        w.u32(GGUF_VERSION)
        w.u64(len(tinfo))
        w.u64(len(kvs) + 3)
        for key, val in kvs:
            if key == 'general.architecture':
                w.kv_string(key, val)
            else:
                w.kv_u32(key, val)
        w.kv_array_f32('whisper.mel_filters', filters)
        w.kv_u32('whisper.token_count', len(tokens))
        w.kv_array_u8('whisper.token_data', bytes(blob))
        for name, ttype, ne, src_off, nb, toff in tinfo:
            w.string(name)
            w.u32(len(ne))
            for d in ne:
                w.u64(d)
            w.u32(ttype)
            w.u64(toff)
        head = buf.getvalue()
        pad = (GGUF_DEFAULT_ALIGNMENT - len(head) % GGUF_DEFAULT_ALIGNMENT) % GGUF_DEFAULT_ALIGNMENT
        # gguf reader computes data_offset = GGML_PAD(header_size, alignment)
        tmp_path = dst_path + '.tmp'
        with open(tmp_path, 'wb') as fd:
            fd.write(head)
            fd.write(b'\0' * pad)
            for name, ttype, ne, src_off, nb, toff in tinfo:
                assert fd.tell() == len(head) + pad + toff, (fd.tell(), len(head) + pad + toff, name)
                fd.write(mm[src_off:src_off + nb])
            if fd.tell() < len(head) + pad + end_pad:
                fd.write(b'\0' * (len(head) + pad + end_pad - fd.tell()))
        os.replace(tmp_path, dst_path)
        print('wrote %s: %d bytes (tensor data at +%d)'
              % (dst_path, os.path.getsize(dst_path), len(head) + pad), file=sys.stderr)
        mm.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    args = ap.parse_args()
    convert(args.src, args.dst)


if __name__ == '__main__':
    main()
