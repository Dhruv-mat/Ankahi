import pytest


@pytest.fixture(autouse=True)
def _reset_auth_lockout():
    """The API's brute-force lockout is module-level state; keep tests independent."""
    try:
        from ankahi.api import main
    except Exception:  # API deps unavailable: nothing to reset
        yield
        return
    main._fails.clear()
    yield
    main._fails.clear()
