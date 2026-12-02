import random

from locust import HttpUser, between, task


class IrisAPIUser(HttpUser):
    """Simulate users requesting Iris predictions."""

    wait_time = between(0.5, 2)

    samples = (
        [5.1, 3.5, 1.4, 0.2],
        [6.0, 2.9, 4.5, 1.5],
        [6.5, 3.0, 5.8, 2.2],
    )

    @task
    def predict(self):
        payload = {"features": [random.choice(self.samples)]}

        self.client.post(
            "/predict/iris/predict",
            json=payload,
        )
