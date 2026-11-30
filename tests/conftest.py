import pytest


@pytest.fixture(autouse=True)
def _reset_rate_limit():
    """The API's per-IP rate limiter is module-level state; keep tests independent."""
    try:
        from ankahi.api import main
    except Exception:  # API deps unavailable: nothing to reset
        yield
        return
    main._hits.clear()
    yield
    main._hits.clear()
