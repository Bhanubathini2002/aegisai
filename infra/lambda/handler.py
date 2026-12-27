"""Serverless webhook ingestion trigger (AWS Lambda): S3 ObjectCreated -> enqueue ingest job."""
import json, os, urllib.request
def handler(event, context):
    records = event.get("Records", [])
    jobs = []
    for record in records:
        key = record["s3"]["object"]["key"]
        jobs.append({"bucket": record["s3"]["bucket"]["name"], "key": key, "action": "ingest"})
    api = os.environ.get("AEGIS_API_URL")
    if api and jobs:
        req = urllib.request.Request(f"{api}/jobs", data=json.dumps(
            {"kind": "ingest_document", "prompts": [j["key"] for j in jobs]}).encode(),
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)
    return {"statusCode": 202, "body": json.dumps({"queued": jobs})}
