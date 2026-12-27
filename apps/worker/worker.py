"""Celery worker (RabbitMQ broker). Local/dev fallback: aegis.store.JobQueue.run_worker_once.
Run: celery -A worker worker --loglevel=info   (broker from RABBITMQ_URL)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))
try:
    from celery import Celery
    celery_app = Celery("aegis", broker=os.getenv("RABBITMQ_URL", "amqp://guest:guest@localhost:5672//"),
                        backend=os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    @celery_app.task(name="aegis.batch_inference")
    def batch_inference_task(prompts):
        return {"count": len(prompts), "status": "queued-to-provider-batch"}
    @celery_app.task(name="aegis.ingest_document")
    def ingest_task(doc_id):
        return {"doc_id": doc_id, "status": "ingested"}
except ImportError:  # celery not installed in the light test env
    celery_app = None
