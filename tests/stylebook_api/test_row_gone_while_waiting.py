"""A request that waits for the place write lock can find its Stylebook gone afterwards."""

from __future__ import annotations

from typing import Any

import pytest
from backfield_db import Stylebook
from fastapi.testclient import TestClient
from sqlalchemy import delete
from sqlmodel import Session
from stylebook_api.routers import stylebook_canonicals

from tests.stylebook_api.test_stylebook_api import (  # noqa: F401 (fixtures)
    _stylebook_test_stack,
    editor_client,
)


def test_the_answer_is_404_and_not_a_server_error(
    editor_client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def deleted_while_waiting(session: Session, **_kwargs: Any) -> None:
        session.execute(
            delete(Stylebook).where(Stylebook.slug == "default"),
            execution_options={"synchronize_session": False},
        )
        session.expire_all()

    monkeypatch.setattr(stylebook_canonicals, "hold_place_writes", deleted_while_waiting)

    response = editor_client.post(
        "/v1/stylebooks/default/canonical-locations", json={"label": "A", "location_type": "city"}
    )

    assert response.status_code == 404
