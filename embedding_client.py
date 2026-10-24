"""Amazon Nova embedding client with S3-backed Bedrock batch indexing."""

from __future__ import annotations

import json
import logging
import time
import uuid
from functools import lru_cache

import boto3
from botocore.config import Config

from config import (
    BEDROCK_BATCH_BUCKET,
    BEDROCK_BATCH_POLL_SECONDS,
    BEDROCK_BATCH_PREFIX,
    BEDROCK_BATCH_ROLE_ARN,
    BEDROCK_BATCH_TIMEOUT_SECONDS,
    BEDROCK_REGION,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
)

logger = logging.getLogger(__name__)

_BATCH_MIN_RECORDS = 100
_BATCH_MAX_RECORDS = 100_000
_TERMINAL_JOB_STATUSES = {
    "Completed", "PartiallyCompleted", "Failed", "Stopped", "Expired",
}


@lru_cache(maxsize=1)
def _aws_clients():
    """Reuse SDK clients and let botocore retry transient AWS errors."""
    sdk_config = Config(
        retries={"total_max_attempts": 5, "mode": "adaptive"},
        connect_timeout=10,
        read_timeout=120,
        max_pool_connections=50,
    )
    return (
        boto3.client("bedrock-runtime", region_name=BEDROCK_REGION, config=sdk_config),
        boto3.client("bedrock", region_name=BEDROCK_REGION, config=sdk_config),
        boto3.client("s3", region_name=BEDROCK_REGION, config=sdk_config),
    )


def _validate_texts(texts: list[str]) -> None:
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Nova embeddings require every input to be non-empty text.")


def _extract_embedding(response_body: dict) -> list[float]:
    embeddings = response_body.get("embeddings") or []
    if not embeddings or not isinstance(embeddings[0].get("embedding"), list):
        raise RuntimeError("Amazon Nova returned no embedding vector.")
    vector = embeddings[0]["embedding"]
    if len(vector) != EMBEDDING_DIMENSION:
        raise RuntimeError(
            f"Amazon Nova returned {len(vector)} dimensions; expected "
            f"{EMBEDDING_DIMENSION}."
        )
    return vector


class NovaEmbeddingClient:
    """Generate RAG index and text-retrieval vectors with Nova Embeddings."""

    @staticmethod
    def _request(text: str, purpose: str) -> dict:
        return {
            "taskType": "SINGLE_EMBEDDING",
            "singleEmbeddingParams": {
                "embeddingPurpose": purpose,
                "embeddingDimension": EMBEDDING_DIMENSION,
                "text": {"truncationMode": "END", "value": text},
            },
        }

    def _embed_one(self, text: str, purpose: str) -> list[float]:
        runtime, _, _ = _aws_clients()
        response = runtime.invoke_model(
            body=json.dumps(self._request(text, purpose)),
            modelId=EMBEDDING_MODEL,
            accept="application/json",
            contentType="application/json",
        )
        with response["body"] as body:
            response_body = json.loads(body.read())
        return _extract_embedding(response_body)

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        """Embed live search queries using Nova's text-retrieval purpose."""
        _validate_texts(texts)
        return [self._embed_one(text, "TEXT_RETRIEVAL") for text in texts]

    def embed_index_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks, using Bedrock batch inference for jobs of 100+ records."""
        if not texts:
            return []
        _validate_texts(texts)

        if bool(BEDROCK_BATCH_BUCKET) != bool(BEDROCK_BATCH_ROLE_ARN):
            raise RuntimeError(
                "Configure both BEDROCK_BATCH_BUCKET and BEDROCK_BATCH_ROLE_ARN "
                "to enable Bedrock batch embedding."
            )

        if not BEDROCK_BATCH_BUCKET or len(texts) < _BATCH_MIN_RECORDS:
            return [self._embed_one(text, "GENERIC_INDEX") for text in texts]
        if BEDROCK_REGION != "us-east-1":
            raise RuntimeError(
                "Nova Multimodal Embeddings batch inference is currently "
                "supported in us-east-1; set BEDROCK_REGION=us-east-1."
            )

        vectors: list[list[float]] = []
        for start in range(0, len(texts), _BATCH_MAX_RECORDS):
            batch = texts[start:start + _BATCH_MAX_RECORDS]
            if len(batch) < _BATCH_MIN_RECORDS:
                vectors.extend(
                    self._embed_one(text, "GENERIC_INDEX") for text in batch
                )
            else:
                vectors.extend(self._embed_index_batch(batch))
        return vectors

    def _embed_index_batch(self, texts: list[str]) -> list[list[float]]:
        _, control, s3 = _aws_clients()
        run_id = uuid.uuid4().hex
        root_prefix = f"{BEDROCK_BATCH_PREFIX}/{run_id}/" if BEDROCK_BATCH_PREFIX else f"{run_id}/"
        input_prefix = f"{root_prefix}input/"
        output_prefix = f"{root_prefix}output/"
        input_jsonl_key = f"{input_prefix}input.jsonl"
        output_uri = f"s3://{BEDROCK_BATCH_BUCKET}/{output_prefix}"
        records: list[str] = []
        expected_ids: set[str] = set()
        job_submitted = False
        job_terminal = False

        try:
            for index, text in enumerate(texts):
                record_id = f"R{index:010d}"
                expected_ids.add(record_id)
                text_key = f"{input_prefix}texts/{record_id}.txt"
                s3.put_object(
                    Bucket=BEDROCK_BATCH_BUCKET,
                    Key=text_key,
                    Body=text.encode("utf-8"),
                    ContentType="text/plain; charset=utf-8",
                )
                model_input = {
                    "taskType": "SINGLE_EMBEDDING",
                    "singleEmbeddingParams": {
                        "embeddingPurpose": "GENERIC_INDEX",
                        "embeddingDimension": EMBEDDING_DIMENSION,
                        "text": {
                            "source": {
                                "s3Location": {
                                    "uri": f"s3://{BEDROCK_BATCH_BUCKET}/{text_key}"
                                }
                            },
                            "truncationMode": "END",
                        },
                    },
                }
                records.append(json.dumps({
                    "recordId": record_id,
                    "modelInput": model_input,
                }, ensure_ascii=False))

            s3.put_object(
                Bucket=BEDROCK_BATCH_BUCKET,
                Key=input_jsonl_key,
                Body=("\n".join(records) + "\n").encode("utf-8"),
                ContentType="application/json",
            )

            job = control.create_model_invocation_job(
                jobName=f"nova-embed-{run_id[:20]}",
                roleArn=BEDROCK_BATCH_ROLE_ARN,
                modelId=EMBEDDING_MODEL,
                modelInvocationType="InvokeModel",
                inputDataConfig={
                    "s3InputDataConfig": {
                        "s3Uri": f"s3://{BEDROCK_BATCH_BUCKET}/{input_prefix}",
                        "s3InputFormat": "JSONL",
                    }
                },
                outputDataConfig={
                    "s3OutputDataConfig": {"s3Uri": output_uri}
                },
            )
            job_arn = job["jobArn"]
            job_submitted = True
            logger.info(
                "Submitted Nova embedding batch job %s (%s records)",
                job_arn,
                len(texts),
            )

            deadline = time.monotonic() + BEDROCK_BATCH_TIMEOUT_SECONDS
            while True:
                status_response = control.get_model_invocation_job(
                    jobIdentifier=job_arn
                )
                status = status_response["status"]
                if status in _TERMINAL_JOB_STATUSES:
                    job_terminal = True
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Nova batch job {job_arn} did not finish within "
                        f"{BEDROCK_BATCH_TIMEOUT_SECONDS} seconds."
                    )
                time.sleep(BEDROCK_BATCH_POLL_SECONDS)

            if status not in {"Completed", "PartiallyCompleted"}:
                raise RuntimeError(
                    f"Nova batch embedding job ended with status {status}: "
                    f"{status_response.get('message', 'no details supplied')}"
                )

            output_uri_from_job = (
                status_response.get("outputDataConfig", {})
                .get("s3OutputDataConfig", {})
                .get("s3Uri", output_uri)
            )
            output_bucket, output_key_prefix = _parse_s3_uri(output_uri_from_job)
            output_bucket = output_bucket or BEDROCK_BATCH_BUCKET
            output_key_prefix = output_key_prefix.rstrip("/") + "/"
            vectors_by_id: dict[str, list[float]] = {}

            paginator = s3.get_paginator("list_objects_v2")
            for page in paginator.paginate(
                Bucket=output_bucket, Prefix=output_key_prefix
            ):
                for item in page.get("Contents", []):
                    key = item["Key"]
                    if not key.endswith(".jsonl.out"):
                        continue
                    response = s3.get_object(Bucket=output_bucket, Key=key)
                    with response["Body"] as body:
                        for line in body.iter_lines():
                            if not line:
                                continue
                            record = json.loads(line)
                            record_id = record.get("recordId")
                            if record.get("error"):
                                raise RuntimeError(
                                    f"Nova batch embedding failed for record "
                                    f"{record_id}: {record['error']}"
                                )
                            model_output = record.get("modelOutput") or {}
                            vectors_by_id[record_id] = _extract_embedding(model_output)

            missing = expected_ids - vectors_by_id.keys()
            if missing:
                raise RuntimeError(
                    f"Nova batch job returned {len(vectors_by_id)} of "
                    f"{len(expected_ids)} embeddings; {len(missing)} records "
                    "were missing."
                )
            return [vectors_by_id[f"R{index:010d}"] for index in range(len(texts))]
        finally:
            if not job_submitted or job_terminal:
                _delete_prefix(s3, BEDROCK_BATCH_BUCKET, root_prefix)
            else:
                logger.warning(
                    "Preserving S3 inputs for still-running Nova batch job %s",
                    job_arn,
                )


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise RuntimeError(f"Bedrock returned an invalid S3 output URI: {uri}")
    bucket, _, key = uri[5:].partition("/")
    return bucket, key


def _delete_prefix(s3_client, bucket: str, prefix: str) -> None:
    """Remove temporary embedding-job inputs and outputs after processing."""
    try:
        paginator = s3_client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            keys = [{"Key": item["Key"]} for item in page.get("Contents", [])]
            for start in range(0, len(keys), 1000):
                s3_client.delete_objects(
                    Bucket=bucket,
                    Delete={"Objects": keys[start:start + 1000], "Quiet": True},
                )
    except Exception:
        logger.exception("Could not clean up temporary Nova embedding objects")


@lru_cache(maxsize=1)
def get_embedding_client() -> NovaEmbeddingClient:
    """Return the shared Nova client used for indexing and query vectors."""
    return NovaEmbeddingClient()
