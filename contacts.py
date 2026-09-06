"""
Contact management for the Malli frontend's Contacts page.

Deliberately independent of the calling/telephony stack (app/, telephony/)
per the "Contact Management UI only" scope for this feature - this module
holds contact data (name + phone number) and nothing about calls,
campaigns, or call status. A JSON file is used instead of a database
since the project has no database dependency yet and contact volume for
a single-operator demo doesn't need one; swapping the storage backend
later only requires changing ContactStore, not the API layer below.

Phone number validation reuses telephony/phone_validation.py's
normalize_phone_number() - the exact same logic already trusted for
outbound calls - rather than a second hand-rolled check.
"""
from __future__ import annotations

import json
import logging
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from telephony.errors import PhoneNumberError
from telephony.phone_validation import normalize_phone_number

logger = logging.getLogger("malli.contacts")

router = APIRouter()

_DATA_FILE = Path(__file__).resolve().parent / "contacts_data.json"
_MAX_NAME_LENGTH = 100


class ContactNameError(Exception):
    """Raised when a user-supplied contact name fails validation."""


def _normalize_name(raw: str) -> str:
    """Trim leading/trailing/collapsed-internal whitespace; reject empty or overlong names."""
    collapsed = " ".join((raw or "").split())
    if not collapsed:
        raise ContactNameError("Name is required.")
    if len(collapsed) > _MAX_NAME_LENGTH:
        raise ContactNameError(f"Name must be {_MAX_NAME_LENGTH} characters or fewer.")
    return collapsed


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Contact:
    id: str
    name: str
    phone_number: str
    created_at: str
    updated_at: str


class ContactStore:
    """
    Thread-safe JSON-file-backed contact store. FastAPI's sync `def`
    routes run in a threadpool, so concurrent requests are a real
    possibility even for a single-operator demo - a lock keeps
    read-modify-write sequences (update/delete) atomic.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def list(self) -> List[Contact]:
        with self._lock:
            return self._read()

    def create(self, name: str, phone_number: str) -> Contact:
        with self._lock:
            contacts = self._read()
            now = _now_iso()
            contact = Contact(
                id=uuid.uuid4().hex,
                name=name,
                phone_number=phone_number,
                created_at=now,
                updated_at=now,
            )
            contacts.append(contact)
            self._write(contacts)
            return contact

    def update(self, contact_id: str, name: str, phone_number: str) -> Optional[Contact]:
        with self._lock:
            contacts = self._read()
            for index, existing in enumerate(contacts):
                if existing.id == contact_id:
                    updated = Contact(
                        id=existing.id,
                        name=name,
                        phone_number=phone_number,
                        created_at=existing.created_at,
                        updated_at=_now_iso(),
                    )
                    contacts[index] = updated
                    self._write(contacts)
                    return updated
            return None

    def delete(self, contact_id: str) -> bool:
        with self._lock:
            contacts = self._read()
            remaining = [c for c in contacts if c.id != contact_id]
            if len(remaining) == len(contacts):
                return False
            self._write(remaining)
            return True

    def _read(self) -> List[Contact]:
        if not self._path.exists():
            return []
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Could not read contacts store (%s), treating as empty.", exc)
            return []
        return [Contact(**item) for item in raw]

    def _write(self, contacts: List[Contact]) -> None:
        self._path.write_text(
            json.dumps([asdict(c) for c in contacts], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


_store = ContactStore(_DATA_FILE)


class ContactRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    name: str = Field(min_length=1)
    phone_number: str = Field(alias="phoneNumber", min_length=1)


class ContactResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    id: str
    name: str
    phone_number: str = Field(alias="phoneNumber")
    created_at: str = Field(alias="createdAt")
    updated_at: str = Field(alias="updatedAt")


def _to_response(contact: Contact) -> ContactResponse:
    return ContactResponse(
        id=contact.id,
        name=contact.name,
        phone_number=contact.phone_number,
        created_at=contact.created_at,
        updated_at=contact.updated_at,
    )


def _validate_payload(payload: ContactRequest):
    try:
        name = _normalize_name(payload.name)
    except ContactNameError as exc:
        raise HTTPException(status_code=400, detail={"error": "invalid_name", "message": str(exc)}) from exc

    try:
        phone_number = normalize_phone_number(payload.phone_number)
    except PhoneNumberError as exc:
        raise HTTPException(
            status_code=400, detail={"error": "invalid_phone_number", "message": str(exc)}
        ) from exc

    return name, phone_number


@router.get("/api/contacts", response_model=List[ContactResponse], response_model_by_alias=True)
def list_contacts() -> List[ContactResponse]:
    return [_to_response(c) for c in _store.list()]


@router.post("/api/contacts", response_model=ContactResponse, response_model_by_alias=True, status_code=201)
def create_contact(payload: ContactRequest) -> ContactResponse:
    name, phone_number = _validate_payload(payload)
    return _to_response(_store.create(name, phone_number))


@router.put("/api/contacts/{contact_id}", response_model=ContactResponse, response_model_by_alias=True)
def update_contact(contact_id: str, payload: ContactRequest) -> ContactResponse:
    name, phone_number = _validate_payload(payload)
    updated = _store.update(contact_id, name, phone_number)
    if updated is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "contact_not_found", "message": f"No contact with id '{contact_id}'."},
        )
    return _to_response(updated)


@router.delete("/api/contacts/{contact_id}", status_code=204)
def delete_contact(contact_id: str) -> Response:
    deleted = _store.delete(contact_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail={"error": "contact_not_found", "message": f"No contact with id '{contact_id}'."},
        )
    return Response(status_code=204)
