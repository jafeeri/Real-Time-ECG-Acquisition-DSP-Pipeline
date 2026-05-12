"""Read raw COM11 lines for 15 seconds, print min/max/mean every second."""
import serial, time, statistics

PORT = "COM11"
BAUD = 115200
DURATION_S = 15

s = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(0.5); s.reset_input_buffer()

t_end = time.time() + DURATION_S
window = []
sec_marker = time.time() + 1
while time.time() < t_end:
    line = s.readline().decode(errors="ignore").strip()
    if not line: continue
    try: v = int(line)
    except ValueError: continue
    window.append(v)
    if time.time() >= sec_marker:
        if window:
            print(f"n={len(window):4d}  min={min(window):4d}  max={max(window):4d}  "
                  f"mean={statistics.mean(window):6.1f}  range={max(window)-min(window):4d}")
        window = []
        sec_marker += 1

s.close()