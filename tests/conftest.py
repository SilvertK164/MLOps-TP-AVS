"""Fixtures compartidas: un S3 falso en una carpeta temporal (sin MinIO) y un Valkey falso."""

import io

import pytest
from botocore.exceptions import ClientError
from redis.exceptions import ConnectionError as ValkeyConnectionError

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


class FakePipeline:
    """Junta los ``set`` y los aplica todos juntos en ``execute``, como el pipeline de redis."""

    def __init__(self, valkey):
        self.valkey = valkey
        self.pending = []

    def set(self, key, value, ex=None):
        self.pending.append((key, value, ex))

    def execute(self):
        self.valkey.executes += 1
        for key, value, ex in self.pending:
            self.valkey.set(key, value, ex=ex)
        self.pending = []


class FakeValkey:
    """Implementa get/set/ttl/pipeline de redis.Redis sobre un dict.

    Con ``down = True`` falla como un Valkey caído (``ConnectionError`` de redis).
    """

    def __init__(self):
        self.data = {}
        self.ttls = {}
        self.executes = 0
        self.down = False

    def set(self, key, value, ex=None):
        self.data[key] = value
        self.ttls[key] = ex

    def get(self, key):
        if self.down:
            raise ValkeyConnectionError("Valkey no responde")
        return self.data.get(key)

    def ttl(self, key):
        # Como redis: -2 si la clave no existe, -1 si no vence.
        if key not in self.data:
            return -2
        return self.ttls[key] if self.ttls[key] is not None else -1

    def pipeline(self):
        return FakePipeline(self)


@pytest.fixture
def valkey():
    return FakeValkey()
