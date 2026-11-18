import requests  # requests to send HTTP calls
import time
import json
from concurrent.futures import ThreadPoolExecutor  # threads suit this since
# sending an HTTP request is mostly I/O waiting for the server's response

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
# executor runs several send_request() calls concurrently instead of one at a time

# ---------------- Run across every required parallelism level ----------------
# Runs every required parallelism level (5, then 10 up to 100) in one
# pass and saves the results so plot_results.py can read them, instead
# of only testing one fixed level.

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