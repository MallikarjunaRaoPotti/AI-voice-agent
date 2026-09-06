import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import contacts
import server
from contacts import ContactStore


@pytest.fixture
def client(tmp_path, monkeypatch):
    """
    Isolated FastAPI app + a fresh JSON-file-backed store per test, so
    tests never touch the real contacts_data.json or leak state between
    each other. Reuses server.py's real exception handler so tests see
    the exact response shape the frontend will see.
    """
    monkeypatch.setattr(contacts, "_store", ContactStore(tmp_path / "contacts.json"))
    app = FastAPI()
    app.include_router(contacts.router)
    app.add_exception_handler(HTTPException, server.http_exception_handler)
    with TestClient(app) as test_client:
        yield test_client


def test_list_contacts_starts_empty(client):
    response = client.get("/api/contacts")

    assert response.status_code == 200
    assert response.json() == []


def test_create_contact_returns_201_with_camel_case_body(client):
    response = client.post("/api/contacts", json={"name": "Ravi Kumar", "phoneNumber": "9876543210"})

    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "Ravi Kumar"
    assert body["phoneNumber"] == "+919876543210"
    assert "id" in body and body["id"]
    assert "createdAt" in body and "updatedAt" in body


def test_created_contact_appears_in_list(client):
    client.post("/api/contacts", json={"name": "Ravi Kumar", "phoneNumber": "9876543210"})
    client.post("/api/contacts", json={"name": "Suresh", "phoneNumber": "9876543211"})

    response = client.get("/api/contacts")

    assert response.status_code == 200
    names = [c["name"] for c in response.json()]
    assert names == ["Ravi Kumar", "Suresh"]


def test_create_contact_trims_and_collapses_whitespace_in_name(client):
    response = client.post("/api/contacts", json={"name": "  Ravi   Kumar  ", "phoneNumber": "9876543210"})

    assert response.status_code == 201
    assert response.json()["name"] == "Ravi Kumar"


def test_create_contact_rejects_empty_name(client):
    response = client.post("/api/contacts", json={"name": "   ", "phoneNumber": "9876543210"})

    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "invalid_name"
    assert "required" in body["message"].lower()


def test_create_contact_rejects_missing_name_field(client):
    response = client.post("/api/contacts", json={"phoneNumber": "9876543210"})

    assert response.status_code == 422  # pydantic's own required-field validation


def test_create_contact_rejects_invalid_phone_number(client):
    response = client.post("/api/contacts", json={"name": "Ravi", "phoneNumber": "123"})

    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "invalid_phone_number"


def test_create_contact_normalizes_phone_number_to_e164(client):
    response = client.post("/api/contacts", json={"name": "Ravi", "phoneNumber": "+91 98765 43210"})

    assert response.status_code == 201
    assert response.json()["phoneNumber"] == "+919876543210"


def test_update_contact_changes_fields_and_preserves_id(client):
    created = client.post("/api/contacts", json={"name": "Ravi Kumar", "phoneNumber": "9876543210"}).json()

    response = client.put(
        f"/api/contacts/{created['id']}",
        json={"name": "Ravi K.", "phoneNumber": "9876543299"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == created["id"]
    assert body["name"] == "Ravi K."
    assert body["phoneNumber"] == "+919876543299"
    assert body["createdAt"] == created["createdAt"]
    assert body["updatedAt"] != created["updatedAt"]


def test_update_nonexistent_contact_returns_404(client):
    response = client.put("/api/contacts/does-not-exist", json={"name": "Ravi", "phoneNumber": "9876543210"})

    assert response.status_code == 404
    assert response.json()["error"] == "contact_not_found"


def test_update_contact_rejects_invalid_phone_number(client):
    created = client.post("/api/contacts", json={"name": "Ravi", "phoneNumber": "9876543210"}).json()

    response = client.put(f"/api/contacts/{created['id']}", json={"name": "Ravi", "phoneNumber": "not-a-number"})

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_phone_number"


def test_delete_contact_returns_204_and_removes_it(client):
    created = client.post("/api/contacts", json={"name": "Ravi", "phoneNumber": "9876543210"}).json()

    delete_response = client.delete(f"/api/contacts/{created['id']}")
    list_response = client.get("/api/contacts")

    assert delete_response.status_code == 204
    assert list_response.json() == []


def test_delete_nonexistent_contact_returns_404(client):
    response = client.delete("/api/contacts/does-not-exist")

    assert response.status_code == 404
    assert response.json()["error"] == "contact_not_found"


def test_contacts_persist_across_store_instances(tmp_path):
    """The JSON file backing must actually persist data, not just live in memory."""
    path = tmp_path / "contacts.json"
    store_a = ContactStore(path)
    store_a.create("Ravi Kumar", "+919876543210")

    store_b = ContactStore(path)

    assert [c.name for c in store_b.list()] == ["Ravi Kumar"]
