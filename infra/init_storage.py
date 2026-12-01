import os
import sys
import time

import boto3
from botocore.config import Config
from botocore.exceptions import EndpointConnectionError


def main():
    client = boto3.client(
        "s3",
        endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"],
        config=Config(connect_timeout=2, read_timeout=3, retries={"total_max_attempts": 1}),
    )
    for attempt in range(45):
        try:
            buckets = {bucket["Name"] for bucket in client.list_buckets()["Buckets"]}
            break
        except EndpointConnectionError:
            if attempt == 44:
                raise
            time.sleep(1)

    for name in sorted({"dvc", "mlflow"} - buckets):
        client.create_bucket(Bucket=name)

    if len(sys.argv) > 1:
        os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
