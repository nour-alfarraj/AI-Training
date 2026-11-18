import requests  # requests to send HTTP calls
import time
import json
from concurrent.futures import ThreadPoolExecutor  # to run parallel requests with threads
"""
ليش استخدمنا Threads؟

لأن إرسال HTTP request فيه I/O waiting.

البرنامج يرسل request ثم ينتظر response من السيرفر.

فالـ threads مناسبة جدًا لهذا النوع من العمل
"""

url = "http://127.0.0.1:8000/predict"  # local server address

data = {
    "review": "This movie was amazing and I really loved it!"
}


# send one request, return the status code -- send HTTP POST request to FastAPI
def send_request():
    response = requests.post(url, json=data)
    return response.status_code


def run_benchmark(total_requests, parallel_requests): # هدف هذا الملف هو benchmarking، يعني قياس أداء الـ API.
    start_time = time.time()  # تبعت عدد معين من الـ requests، بعدد معين من الـ parallel requests، وتقيس كم أخذوا وقت.

    with ThreadPoolExecutor(max_workers=parallel_requests) as executor:
        results = list(
            executor.map(
                lambda _: send_request(),
                range(total_requests)
            )
        )

    end_time = time.time()
    total_time = end_time - start_time
    successful = results.count(200)

    return total_time, successful
"""
executor هون ببساطة هو الأداة اللي بتساعدنا نشغّل عدة send_request() بشكل متزامن/متوازي نسبيًا بدل ما نبعتهم واحد واحد.

              FastAPI
                 ↑
       5 requests at a time
       ↑  ↑  ↑  ↑  ↑
      R1 R2 R3 R4 R5
       
      ثم R6 R7 R8 R9 R10
       
      ... لحد R1000
"""

# ---------------- Run across every required parallelism level ----------------
"""
This loop is what actually satisfies both assignment bullet points:
- "send 1000 requests, each 5 in parallel" -> parallel=5
- "10 in parallel, gradually increase up to 100" -> parallel=10,20,40,60,80,100
The original fixed parallel_requests=100 version only ran ONE of these
levels, so it could not answer the assignment's parallelism comparison
on its own -- this loop runs every required level and saves the results
so plot_results.py can read them.
"""

total_requests = 1000 # Send 1000 requests.
parallel_levels = [5, 10, 20, 40, 60, 80, 100]

benchmark_results = []

for parallel in parallel_levels:
    total_time, successful = run_benchmark(total_requests, parallel)

    print(
        f"Parallel: {parallel:3d} | "
        f"Successful: {successful}/{total_requests} | "
        f"Total time: {total_time:.4f} sec"
    )

    benchmark_results.append({
        "parallel_requests": parallel,
        "total_requests": total_requests,
        "successful_requests": successful,
        "total_time": total_time
    })

with open("benchmark_results.json", "w") as f:
    json.dump(benchmark_results, f, indent=2)

print("\nSaved results to benchmark_results.json")

"""
client.py
    │
    ├── 1000 requests
    │
    ├── 5 parallel
    ├── 10 parallel
    ├── 20 parallel
    ├── ...
    └── 100 parallel
             │
             ▼
        Measure time
             │
             ▼
   Calculate throughput
             │
             ▼
      plot_results.py
             │
       ┌─────┴─────┐
       ▼           ▼
 Processing      Throughput
   Time            Graph
"""