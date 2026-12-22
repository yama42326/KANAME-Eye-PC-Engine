python3 - <<'EOF'
import time, gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
import numpy as np
Gst.init(None)
a = np.zeros((5760, 2160), np.uint8)

def t(name, f):
    s = time.perf_counter()
    for _ in range(5): r = f()
    print(f"{name}: {(time.perf_counter()-s)/5*1000:.1f} ms")
    return r

b = t("copy", a.copy)
d = t("tobytes", a.tobytes)
t("new_wrapped", lambda: Gst.Buffer.new_wrapped(d))
def fill():
    buf = Gst.Buffer.new_allocate(None, len(d), None)
    buf.fill(0, d)
    return buf
t("allocate+fill", fill)
EOF

