import numpy as np, os, glob, datetime
files = sorted(glob.glob(r"D:\Rob\Spinal_Shock\**\*.ap.bin", recursive=True))
for f in files:
    if "catgt" in f.lower() or "tcat" in f: continue
    n = os.path.getsize(f)//(2*385)
    if n < 30000*20: continue
    m = np.memmap(f, np.int16, 'r', shape=(n, 385))
    pts = np.linspace(0.02, 0.98, 25)
    ok = [bool(np.any(m[int(p*n):int(p*n)+300, :384])) for p in pts]
    mt = datetime.datetime.fromtimestamp(os.path.getmtime(f)).strftime("%Y-%m-%d %H:%M")
    flag = "OK " if all(ok) else ("ZEROED" if sum(ok) <= 1 else f"PARTIAL {sum(ok)}/25")
    print(f"{flag:12s} {mt}  {n/30000:7.0f}s  {f[20:]}")
