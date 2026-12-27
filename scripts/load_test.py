"""Throughput vs latency load test (Locust). Run: make load"""
try:
    from locust import HttpUser, between, task
    class AegisUser(HttpUser):
        wait_time = between(0.1, 0.5)
        def on_start(self):
            r = self.client.post("/auth/login", json={"user_id": "load", "role": "analyst"})
            self.headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
        @task(3)
        def chat(self):
            self.client.post("/chat", json={"question": "annual leave days policy"}, headers=self.headers)
        @task(1)
        def health(self):
            self.client.get("/healthz")
except ImportError:
    print("install locust: pip install locust")
