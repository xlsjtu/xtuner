from types import SimpleNamespace

import pytest
from brainpp_scoped_query import RJOB_LABEL, _ScopedAPI, scope_brainpp_replica_queries


@pytest.fixture(autouse=True)
def clear_github_output(monkeypatch):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)


def page(job="ci-test", continuation=None):
    return dict(
        items=[dict(metadata=dict(labels={RJOB_LABEL: job}))],
        metadata={"continue": continuation} if continuation else {},
    )


class API:
    def __init__(self, pages):
        self.pages = iter(pages)
        self.calls = []

    def list_namespaced_custom_object(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return next(self.pages)


def test_exact_selector_and_pagination_preserve_existing_scope():
    api = API([page(continuation="page-two"), page()])
    result = _ScopedAPI(api, "ci-test").list_namespaced_custom_object(
        group="rjob.brainpp.cn",
        version="v1alpha1",
        namespace="original",
        plural="replicas",
        label_selector="kind=worker",
        _request_timeout=7,
    )
    assert len(result["items"]) == 2
    assert "continue" not in result["metadata"]
    for args, query in api.calls:
        assert args == ()
        assert query["namespace"] == "original"
        assert query["label_selector"] == f"kind=worker,{RJOB_LABEL}=ci-test"
        assert query["limit"] == 100
        assert query["resource_version"] == "0"
        assert query["_request_timeout"] == 7
    assert api.calls[1][1]["_continue"] == "page-two"


def test_positional_replica_query_is_scoped():
    api = API([page()])
    _ScopedAPI(api, "ci-test").list_namespaced_custom_object("group", "version", "namespace", "replicas")
    assert api.calls[0][1]["label_selector"] == f"{RJOB_LABEL}=ci-test"


def test_non_replica_queries_are_unchanged():
    expected = dict(items=["job"])
    api = API([expected])
    assert _ScopedAPI(api, "ci-test").list_namespaced_custom_object(plural="rjobs") is expected
    assert api.calls == [((), dict(plural="rjobs"))]


def test_unrelated_replicas_and_repeated_pages_are_rejected():
    with pytest.raises(RuntimeError, match="another RJob"):
        _ScopedAPI(API([page("unrelated")]), "ci-test").list_namespaced_custom_object(plural="replicas")
    with pytest.raises(RuntimeError, match="repeated"):
        _ScopedAPI(
            API([page(continuation="same"), page(continuation="same")]), "ci-test"
        ).list_namespaced_custom_object(plural="replicas")


def test_adapter_does_not_mutate_shared_client_or_other_backends():
    class Cluster:
        def _get_job_info_with_client(self, client, job_id):
            assert client.namespace == "original"
            return client.api.list_namespaced_custom_object(plural="replicas")

    api = API([page()])
    client = SimpleNamespace(api=api, namespace="original")
    assert scope_brainpp_replica_queries(Cluster)()._get_job_info_with_client(client, "ci-test")["items"]
    assert client.api is api
    assert scope_brainpp_replica_queries(object) is object


def test_static_clusterx_method_is_supported():
    class Cluster:
        @staticmethod
        def _get_job_info_with_client(client, job_id):
            return client.api.list_namespaced_custom_object(plural="replicas")

    client = SimpleNamespace(api=API([page()]))
    assert scope_brainpp_replica_queries(Cluster)()._get_job_info_with_client(client, "ci-test")["items"]


def test_selector_injection_is_rejected():
    with pytest.raises(ValueError, match="invalid"):
        _ScopedAPI(None, "ci-test,other=value")


@pytest.mark.parametrize("verbose", [False, True])
def test_public_status_path_forwards_optional_arguments(monkeypatch, tmp_path, verbose):
    output = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    client = SimpleNamespace(api=API([page()]), namespace="ailab-llmshare", cluster_entry="https://h.pjlab.org.cn")

    class Cluster:
        def get_job_info(self, job_id):
            return self._get_job_info_with_client(client, job_id, verbose=verbose)

        @staticmethod
        def _get_job_info_with_client(client, job_id, verbose=False):
            assert verbose is expected_verbose
            return client.api.list_namespaced_custom_object(plural="replicas")

    expected_verbose = verbose
    assert scope_brainpp_replica_queries(Cluster)().get_job_info("ci-test")["items"]
    assert "rjob_namespace=ailab-llmshare\n" in output.read_text()
    assert "rjob_endpoint=https://h.pjlab.org.cn\n" in output.read_text()


def test_cleanup_target_recorded_before_query_failure(monkeypatch, tmp_path):
    output = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    client = SimpleNamespace(api=None, namespace="ailab-llmshare", cluster_entry="https://h.pjlab.org.cn")

    class Cluster:
        def _get_job_info_with_client(self, client, job_id):
            raise TimeoutError("scheduler")

    with pytest.raises(TimeoutError):
        scope_brainpp_replica_queries(Cluster)()._get_job_info_with_client(client, "ci-test")
    assert "rjob_id=ci-test\n" in output.read_text()
