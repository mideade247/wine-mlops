import requests
import time
import random
from concurrent.futures import ThreadPoolExecutor
import statistics

API_URL = "http://localhost:8000/predict"

def generate_random_sample():
    return {
        "sepal_length": round(random.uniform(4.0, 8.0), 1),
        "sepal_width": round(random.uniform(2.0, 5.0), 1),
        "petal_length": round(random.uniform(1.0, 7.0), 1),
        "petal_width": round(random.uniform(0.1, 3.0), 1)
    }

def make_request():
    start = time.time()
    try:
        response = requests.post(API_URL, json=generate_random_sample(), timeout=5)
        latency = time.time() - start
        return {
            "success": response.status_code == 200,
            "latency": latency,
            "status_code": response.status_code
        }
    except Exception as e:
        return {
            "success": False,
            "latency": time.time() - start,
            "error": str(e)
        }

def run_load_test(num_requests=100, concurrency=10):
    print(f"🚀 Starting load test: {num_requests} requests with {concurrency} concurrent workers")
    
    latencies = []
    successes = 0
    failures = 0
    
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(executor.map(lambda x: make_request(), range(num_requests)))
    
    for result in results:
        if result["success"]:
            successes += 1
            latencies.append(result["latency"])
        else:
            failures += 1
    
    print(f"\n📊 Results:")
    print(f"  Success: {successes}/{num_requests} ({successes/num_requests*100:.1f}%)")
    print(f"  Failures: {failures}")
    print(f"  Avg Latency: {statistics.mean(latencies)*1000:.1f}ms")
    print(f"  P95 Latency: {statistics.quantiles(latencies, n=20)[18]*1000:.1f}ms")
    print(f"  Max Latency: {max(latencies)*1000:.1f}ms")
    
    return successes/num_requests

if __name__ == "__main__":
    # Run different load scenarios
    scenarios = [
        (50, 5),    # Low load
        (200, 20),  # Medium load
        (500, 50),  # High load
    ]
    
    for reqs, conc in scenarios:
        success_rate = run_load_test(reqs, conc)
        time.sleep(2)  # Cooldown