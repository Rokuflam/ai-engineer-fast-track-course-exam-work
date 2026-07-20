"""Typed views over the dynamic (SQL) side of the knowledge base."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

TariffType = Literal["hourly", "daily_max", "evening", "weekly"]
ReservationStatus = Literal["pending", "confirmed", "rejected", "cancelled"]

# Deliberately permissive: this is an international car park, not a plate-format authority.
# We normalise case and spacing and reject anything that is obviously not a plate.
PLATE_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9 -]{1,10}[A-Z0-9]$")


class ParkingLot(BaseModel):
    code: str
    name: str
    address: str
    latitude: float
    longitude: float
    total_spaces: int
    height_limit_m: float | None = None
    is_covered: bool = False


class Availability(BaseModel):
    lot_code: str
    available_spaces: int
    accessible_available: int = 0
    ev_available: int = 0
    updated_at: datetime

    @property
    def is_full(self) -> bool:
        return self.available_spaces <= 0


class OpeningHours(BaseModel):
    lot_code: str
    day_of_week: int = Field(ge=0, le=6)
    opens: str | None = None
    closes: str | None = None
    is_24h: bool = False
    is_closed: bool = False

    @property
    def day_name(self) -> str:
        return DAY_NAMES[self.day_of_week]

    def describe(self) -> str:
        if self.is_closed:
            return f"{self.day_name}: closed"
        if self.is_24h:
            return f"{self.day_name}: open 24 hours"
        return f"{self.day_name}: {self.opens}–{self.closes}"


class Tariff(BaseModel):
    lot_code: str
    tariff_type: TariffType
    amount: float
    currency: str = "GBP"
    notes: str | None = None


class ReservationRequest(BaseModel):
    """A complete, validated reservation ready to be persisted."""

    lot_code: str
    first_name: str = Field(min_length=1, max_length=80)
    last_name: str = Field(min_length=1, max_length=80)
    plate: str
    starts_at: datetime
    ends_at: datetime

    @field_validator("first_name", "last_name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("name must not be blank")
        return cleaned

    @field_validator("plate")
    @classmethod
    def _normalise_plate(cls, value: str) -> str:
        cleaned = " ".join(value.upper().split())
        if not PLATE_PATTERN.match(cleaned):
            raise ValueError(f"{value!r} does not look like a vehicle registration")
        return cleaned

    @model_validator(mode="after")
    def _check_period(self) -> ReservationRequest:
        if self.ends_at <= self.starts_at:
            raise ValueError("the end of the period must be after its start")
        if (self.ends_at - self.starts_at).days > 30:
            raise ValueError("a single reservation may not exceed 30 consecutive days")
        return self


class Reservation(ReservationRequest):
    """A persisted reservation."""

    reference: str
    status: ReservationStatus = "pending"
    decision_note: str | None = None
    created_at: datetime
    updated_at: datetime
