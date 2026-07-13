"""issue_eval — compare LLMs on GitHub-issue classification by accuracy, cost, and latency.

Data flows one way: classify -> score -> report. The runner calls the model and persists
one record per call; scoring and metrics are pure functions over those records; the UI
only reads persisted artifacts. This means re-scoring never re-calls the API, and the
scoring logic has no I/O to mock in tests.
"""

__version__ = "0.1.0"
