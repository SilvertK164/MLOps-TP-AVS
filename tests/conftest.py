"""Fixtures compartidas: un S3 falso en una carpeta temporal (sin MinIO)."""

import io

import pytest
from botocore.exceptions import ClientError

from burnout import storage


class FakeS3:
    """Implementa get_object/put_object de boto3 sobre una carpeta local."""

    def __init__(self, root):
        self.root = root

    def put_object(self, Bucket, Key, Body):
        path = self.root / Bucket / Key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Body)

    def get_object(self, Bucket, Key):
        path = self.root / Bucket / Key
        if not path.exists():
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": io.BytesIO(path.read_bytes())}


@pytest.fixture
def fake_s3(tmp_path, monkeypatch):
    s3 = FakeS3(tmp_path)
    monkeypatch.setattr(storage, "_client", lambda: s3)
    return s3
