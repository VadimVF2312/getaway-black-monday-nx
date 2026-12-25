"""Joins PPM frames into one PNG for a quick look: sheet.py out.png WxH[+x0,y0,x1,y1] frames... [/ WxH frames...]"""
import struct, sys, zlib

def cell(path, W, H, box):
    b = open(path, 'rb').read(); w, h = map(int, b[:20].split()[1:3]); b = memoryview(b)[-w * h * 3:]
    xs = [int((box[0] + (box[2] - box[0]) * x / W) * w) * 3 for x in range(W)]; rows = []
    for y in range(H):
        at = int((box[1] + (box[3] - box[1]) * y / H) * h) * w * 3; r = bytes(b[at:at + w * 3])
        rows.append(b''.join([r[x:x + 3] for x in xs]))
    return rows

out, rows, group = sys.argv[1], [], []
for a in sys.argv[2:] + ['/']:
    if a != '/': group.append(a); continue
    size, _, box = group[0].partition('+'); W, H = map(int, size.split('x'))
    cells = [cell(p, W, H, [float(v) for v in box.split(',')] if box else [0, 0, 1, 1]) for p in group[1:]]
    rows += [b''.join(c[y] for c in cells) for y in range(H)]; group = []
w = max(map(len, rows)); raw = b''.join(b'\0' + r.ljust(w, b'\0') for r in rows)
chunk = lambda t, x: struct.pack('>I', len(x)) + t + x + struct.pack('>I', zlib.crc32(t + x))
open(out, 'wb').write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w // 3, len(rows), 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 1)) + chunk(b'IEND', b''))
