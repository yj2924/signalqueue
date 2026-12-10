"""Cloud integration test: read raw CFPB exports from S3 (mocked with moto, no AWS account)."""

import boto3
import pyarrow.dataset as ds
from moto import mock_aws

from signalqueue.ingest import ingest, list_input_files


@mock_aws
def test_ingest_from_s3(fixture_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    s3 = boto3.client("s3", region_name="us-east-1")
    s3.create_bucket(Bucket="cfpb-test")
    s3.upload_file(str(fixture_csv), "cfpb-test", "cfpb/raw/complaints_small.csv")
    s3.put_object(Bucket="cfpb-test", Key="cfpb/raw/README.txt", Body=b"not data")

    files = list_input_files("s3://cfpb-test/cfpb/raw/")
    assert files == ["s3://cfpb-test/cfpb/raw/complaints_small.csv"]

    out = tmp_path / "processed"
    summary = ingest("s3://cfpb-test/cfpb/raw/", str(out), chunksize=200)
    assert summary["rows_valid"] == 535
    dataset = ds.dataset(str(out), format="parquet", partitioning="hive")
    assert dataset.count_rows() == 535
