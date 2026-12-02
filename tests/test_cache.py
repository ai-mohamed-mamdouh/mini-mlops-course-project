import json
from unittest.mock import Mock

import pytest

from mini_mlopscourse_project.memory.cache import redis_client
from mini_mlopscourse_project.memory.cache.redis_service import RedisService


def test_redis_client_delegates(monkeypatch):
    constructor = Mock()
    monkeypatch.setattr(redis_client.redis, "Redis", constructor)
    client = redis_client.RedisClient("localhost", 6379)
    constructor.assert_called_once_with(
        host="localhost", port=6379, db=1, decode_responses=True
    )
    connection = constructor.return_value
    assert client.set("key", "value", 60) is connection.set.return_value
    connection.set.assert_called_once_with("key", "value", ex=60)
    assert client.get("key") is connection.get.return_value
    connection.get.assert_called_once_with("key")
    assert client.exists("key") is connection.exists.return_value
    connection.exists.assert_called_once_with("key")
    assert client.delete("key") is connection.delete.return_value
    connection.delete.assert_called_once_with("key")


def test_cache_key_deterministic_and_input_sensitive(features):
    service = RedisService(Mock())
    key = service._generate_key(features)
    assert key.startswith("prediction:")
    assert len(key.split(":")[1]) == 32
    assert key == service._generate_key([row.copy() for row in features])
    assert key != service._generate_key(features[::-1])


@pytest.mark.parametrize("expiry", [None, 120])
def test_cache_save(features, expiry):
    client = Mock()
    service = RedisService(client)
    prediction = [{"preds": [0], "proba": [[0.8, 0.1, 0.1]]}]
    if expiry is None:
        service.save_prediction(features, prediction)
    else:
        service.save_prediction(features, prediction, expire=expiry)
    key, value, ttl = client.set.call_args.args
    assert key == service._generate_key(features)
    assert json.loads(value) == prediction
    assert ttl == (3600 if expiry is None else expiry)


def test_cache_hit_and_delete(features):
    client = Mock()
    service = RedisService(client)
    expected = [{"preds": [0]}]
    client.get.return_value = json.dumps(expected)
    assert service.get_prediction(features) == expected
    client.get.assert_called_once_with(service._generate_key(features))
    assert service.delete_prediction(features) is client.delete.return_value
    client.delete.assert_called_once_with(service._generate_key(features))


@pytest.mark.parametrize("value", [None, ""])
def test_cache_miss(features, value):
    client = Mock()
    client.get.return_value = value
    assert RedisService(client).get_prediction(features) is None


def test_cache_invalid_json(features):
    client = Mock()
    client.get.return_value = "not JSON"
    with pytest.raises(json.JSONDecodeError):
        RedisService(client).get_prediction(features)
