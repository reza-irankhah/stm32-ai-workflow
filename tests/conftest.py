import sys

import pytest


@pytest.fixture
def real_graph_libs(monkeypatch):
    """test_build_check_node and test_router replace langgraph and langchain_core by stubs
    for the whole run. The agent tests need the real packages."""
    stubs = {top for top in ("langgraph", "langchain_core")
             if top in sys.modules and not getattr(sys.modules[top], "__path__", None)}
    for name in list(sys.modules):
        if name.split(".")[0] in stubs:
            monkeypatch.delitem(sys.modules, name)
