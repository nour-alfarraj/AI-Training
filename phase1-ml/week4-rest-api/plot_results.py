import json
import matplotlib.pyplot as plt

# ---------------- Results ----------------
# read the results client.py produced, instead of copying numbers by hand
# re-running client.py and plot_results.py always stay in sync.

with open("benchmark_results.json") as f:
    benchmark_results = json.load(f)

parallel_requests = [r["parallel_requests"] for r in benchmark_results]
total_times = [r["total_time"] for r in benchmark_results]
total_requests = benchmark_results[0]["total_requests"]

# ---------------- Calculate Throughput ----------------
throughput = [
    total_requests / time
    for time in total_times
]
"""
مثلاً لو:

1000 requests
10 seconds

فالـ throughput:

100 requests/second

يعني:

الـ API عالجت بمعدل 100 request كل ثانية
"""

# ---------------- Print Results ----------------
print("Benchmark Results")
print("-" * 55)

for parallel, time, speed in zip(
    parallel_requests,
    total_times,
    throughput
):
    print(
        f"Parallel: {parallel:3d} | "
        f"Time: {time:.4f} sec | "
        f"Throughput: {speed:.2f} req/sec"
    )

# ---------------- Find Maximum Throughput ----------------
max_index = throughput.index(max(throughput))

print("\nMaximum throughput:")
print(f"Parallel requests: {parallel_requests[max_index]}") # كم parallel requests كانت مستخدمة عند أعلى throughput
print(f"Throughput: {throughput[max_index]:.2f} requests/sec") # موقعها 


# =========================================================
# Plot 1: Parallel Requests vs Total Processing Time
# =========================================================

plt.figure()

plt.plot(
    parallel_requests,
    total_times,
    marker="o"
)

plt.xlabel("Number of Parallel Requests")
plt.ylabel("Total Processing Time (seconds)")
plt.title("Parallel Requests vs Total Processing Time")

plt.grid(True)

plt.savefig("processing_time.png", dpi=300, bbox_inches="tight")

plt.show()


# =========================================================
# Plot 2: Parallel Requests vs Throughput
# =========================================================

plt.figure()

plt.plot(
    parallel_requests,
    throughput,
    marker="o"
)

plt.xlabel("Number of Parallel Requests")
plt.ylabel("Throughput (requests/second)")
plt.title("Parallel Requests vs Throughput")

plt.grid(True)

plt.savefig("throughput.png", dpi=300, bbox_inches="tight")
plt.show()