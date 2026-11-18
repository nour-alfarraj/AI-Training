# Notes — week4-rest-api

Detailed theory notes, Q&A, and the author's originally-recorded results from the training plan — moved out of the code for readability. See the .py files for the implementation.

## svm.py — how SVM works and how it differs from Logistic Regression

Logistic Regression computes a probability for each point using *all* the data. SVM instead finds the line that maximizes the margin between classes, based only on the closest points (support vectors) — far points have zero influence.

Hard margin assumes perfect separation (rarely realistic for real data like IMDB reviews). Soft margin allows some mistakes near the boundary, with a penalty for each. `C` controls the tolerance for mistakes: large C = strict, narrower margin, closer to hard margin (risk of overfitting); small C = tolerant, wider margin, closer to soft margin.

**Author's original results:**

Hard margin: Training accuracy = 99.99%, validation accuracy = 86.55% — clear evidence of overfitting.

Soft margin, tuning C on validation F1:

| C | Validation F1 |
|---|---|
| 0.001 | 0.8960 |
| 0.01 | **0.9004** (best) |
| 0.1 | 0.8823 |
| 1 | 0.8727 |
| 10 | 0.8667 |

Final model (C=0.01) on the test set: **Accuracy 90.32%, F1 90.37%** — compared to hard margin's 99.99% train / 86.55% validation, hard margin was too strict on the training data while soft margin allowed some mistakes and generalized better to unseen data. Smaller C performed better in this experiment overall.

## client.py / plot_results.py — REST API load test

`client.py` load-tests the FastAPI model server: threads are used because sending an HTTP request is mostly I/O waiting for the server's response, so several `send_request()` calls run concurrently instead of one at a time. The benchmark loop runs 1000 requests at every required parallelism level (5, then 10 up to 100) in one pass and saves the results to `benchmark_results.json`, instead of only testing one fixed level.

`plot_results.py` reads that JSON (instead of copying numbers by hand, so re-running both scripts always stays in sync), computes throughput (`total_requests / total_time`, e.g. 1000 requests / 10 sec = 100 req/sec), prints a table, finds the parallelism level with maximum throughput, and plots two charts: parallel requests vs. total processing time, and parallel requests vs. throughput.
