"""Generate an aligned C99 header embedding a .vcbin weight file into the standalone CLI."""
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
data = src.read_bytes()
lines = [
    "#if defined(_MSC_VER)",
    f"static __declspec(align(64)) const unsigned char vc_embedded_weights[{len(data)}] = {{",
    "#elif defined(__GNUC__) || defined(__clang__)",
    f"static const unsigned char vc_embedded_weights[{len(data)}] __attribute__((aligned(64))) = {{",
    "#else",
    f"static const unsigned char vc_embedded_weights[{len(data)}] = {{",
    "#endif",
]
for i in range(0, len(data), 24):
    lines.append("  " + ",".join(str(b) for b in data[i : i + 24]) + ",")
lines.append("};")
dst.write_text("\n".join(lines) + "\n")
