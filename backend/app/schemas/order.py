from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.auth import normalize_delivery_name, normalize_indian_mobile
from app.schemas.commerce import CartItemOut


VALID_PAYMENT_METHODS = frozenset({"cod", "upi"})


def normalize_payment_method(value: str | None) -> str:
    if value is None:
        return "cod"
    cleaned = str(value).strip().lower()
    if not cleaned:
        return "cod"
    if cleaned not in VALID_PAYMENT_METHODS:
        raise ValueError("Invalid payment_method: must be 'cod' or 'upi'")
    return cleaned


class PreviewRequest(BaseModel):
    confirm_high_value: bool = False
    payment_method: str | None = "cod"

    @field_validator("payment_method")
    @classmethod
    def validate_payment_method(cls, value: str | None) -> str:
        return normalize_payment_method(value)


class PreviewResponse(BaseModel):
    status: str = "READY"
    message: str | None = None
    confirmation_id: str | None = None
    restaurant_id: str
    restaurant_name: str
    restaurant_city: str | None = None
    distance_km: float | None = None
    items: list[CartItemOut]
    total: int
    eta_minutes: int
    delivery_name: str | None = None
    delivery_address: str | None = None
    delivery_mobile: str | None = None
    payment_method: str = "cod"
    name_missing: bool = False
    address_missing: bool
    mobile_missing: bool
    expires_at: datetime | None = None
    requires_high_value_confirmation: bool


class PlaceOrderRequest(BaseModel):
    confirmation_id: str
    payment_method: str | None = "cod"

    @field_validator("payment_method")
    @classmethod
    def validate_payment_method(cls, value: str | None) -> str:
        return normalize_payment_method(value)


class OrderItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    dish_id: str
    dish_name: str
    unit_price: int
    quantity: int
    line_total: int


class OrderOut(BaseModel):
    id: int
    order_code: str
    restaurant_id: str
    restaurant_name: str
    restaurant_city: str | None = None
    status: str
    status_label: str = ""
    payment_method: str = "cod"
    refund_message: str | None = None
    total: int
    eta_minutes: int
    minutes_remaining: int = 0
    delivery_address: str | None = None
    delivery_mobile: str | None = None
    placed_at: datetime
    items: list[OrderItemOut]


class EvalTokenRequest(BaseModel):
    name: str | None = None
    diet: str | None = None
    allergens: list[str] = Field(default_factory=list)
    city: str | None = None
    budget: int | None = None
    address: str | None = None
    mobile: str | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if value.strip().lower() == "guest":
            return "Guest"
        return normalize_delivery_name(value)

    @field_validator("mobile")
    @classmethod
    def validate_mobile(cls, value: str | None) -> str | None:
        return normalize_indian_mobile(value)


class EvalTokenResponse(BaseModel):
    token: str
