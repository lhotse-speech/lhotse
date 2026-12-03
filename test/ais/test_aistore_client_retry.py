import pytest

pytest.importorskip("aistore")

from aistore.sdk.errors import ErrObjNotFound
from requests.exceptions import ConnectTimeout
from tenacity import wait_none

from lhotse.serialization import get_aistore_client, is_aistore_available


@pytest.fixture
def network_retry(monkeypatch):
    monkeypatch.setenv("AIS_ENDPOINT", "http://localhost:51080")
    get_aistore_client.cache_clear()
    is_aistore_available.cache_clear()
    client, _ = get_aistore_client()
    yield client.retry_config.network_retry.copy(wait=wait_none(), before_sleep=None)
    get_aistore_client.cache_clear()
    is_aistore_available.cache_clear()


def _attempts(retrying, error):
    attempts = []

    def request():
        attempts.append(1)
        raise error

    with pytest.raises(type(error)):
        retrying(request)
    return len(attempts)


def test_missing_object_is_not_retried(network_retry):
    error = ErrObjNotFound(
        404, "object not found", "http://localhost:51080/v1/objects/b/o", None
    )
    assert _attempts(network_retry, error) == 1


def test_network_errors_are_still_retried(network_retry):
    assert _attempts(network_retry, ConnectTimeout()) > 1
