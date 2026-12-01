import socket
import json

UDP_PORT = 4210
NUM_SAMPLES = 1000
BASELINE_FILE = "baseline.json"

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", UDP_PORT))
print(f"Listening on UDP port {UDP_PORT}...")
print("Make sure sensors/magnets are in the resting 'no touch' position.")
input("Press Enter to start baseline capture...")

readings = []
while len(readings) < NUM_SAMPLES:
    data, addr = sock.recvfrom(1024)
    line = data.decode().strip()

    try:
        s1x, s1y, s1z, s2x, s2y, s2z = map(int, line.split(","))
    except ValueError:
        continue

    if -9999 in (s1x, s1y, s1z, s2x, s2y, s2z):
        continue  # skip failed reads

    readings.append((s1x, s1y, s1z, s2x, s2y, s2z))
    if len(readings) % 200 == 0:
        print(f"  {len(readings)}/{NUM_SAMPLES} collected...")

# Average each column
n = len(readings)
avg = [sum(r[i] for r in readings) / n for i in range(6)]

baseline = {
    "sensor1": {"x": avg[0], "y": avg[1], "z": avg[2]},
    "sensor2": {"x": avg[3], "y": avg[4], "z": avg[5]},
}

with open(BASELINE_FILE, "w") as f:
    json.dump(baseline, f, indent=2)

print(f"\nBaseline saved to {BASELINE_FILE}:")
print(json.dumps(baseline, indent=2))
sock.close()
