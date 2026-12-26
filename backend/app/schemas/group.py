from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.order import OrderItemOut, normalize_payment_method


class GroupCreateRequest(BaseModel):
    restaurant_id: str = Field(..., min_length=1)


class GroupCreateResponse(BaseModel):
    code: str
    join_path: str
    restaurant_id: str
    restaurant_name: str
    host_member_id: int


class GroupJoinRequest(BaseModel):
    display_name: str = Field(..., min_length=1, max_length=40)


class GroupJoinResponse(BaseModel):
    group_code: str
    member_id: int
    display_name: str
    guest_token: str


class GroupItemAddRequest(BaseModel):
    dish_id: str = Field(..., min_length=1)
    quantity: int = Field(default=1, gt=0)


class GroupItemOut(BaseModel):
    id: int
    member_id: int
    dish_id: str
    dish_name: str
    unit_price: int
    quantity: int
    line_total: int
    veg_type: str
    is_veg: bool = True
    allergens: list[str] = Field(default_factory=list)


class GroupMemberOut(BaseModel):
    id: int
    display_name: str
    is_host: bool
    items: list[GroupItemOut] = Field(default_factory=list)
    subtotal: int = 0


class GroupOrderSummaryOut(BaseModel):
    id: int
    order_code: str
    status: str
    status_label: str
    payment_method: str = "cod"
    total: int
    eta_minutes: int
    minutes_remaining: int
    restaurant_name: str
    restaurant_city: str | None = None
    placed_at: datetime
    items: list[OrderItemOut] = Field(default_factory=list)


class GroupViewOut(BaseModel):
    id: int
    code: str
    join_path: str
    status: str
    host_name: str = "Host"
    delivery_city: str | None = None
    restaurant_id: str
    restaurant_name: str
    restaurant_city: str | None = None
    restaurant_is_open: bool
    members: list[GroupMemberOut] = Field(default_factory=list)
    items_total: int = 0
    delivery_fee: int = 0
    delivery_fee_per_person: int = 0
    grand_total: int = 0
    order: GroupOrderSummaryOut | None = None


class GroupItemAddResponse(BaseModel):
    item: GroupItemOut
    is_veg: bool = True
    veg_type: str = "veg"
    allergens: list[str] = Field(default_factory=list)
    group: GroupViewOut


class GroupMemberShareOut(BaseModel):
    member_id: int
    display_name: str
    is_host: bool
    items_subtotal: int
    delivery_share: int
    total: int


class GroupPlaceRequest(BaseModel):
    confirmation_id: str | None = None
    confirm_high_value: bool = False
    payment_method: str | None = "cod"

    @field_validator("payment_method")
    @classmethod
    def validate_payment_method(cls, value: str | None) -> str:
        return normalize_payment_method(value)


class GroupPlacePreviewResponse(BaseModel):
    mode: Literal["preview"] = "preview"
    confirmation_id: str
    code: str
    restaurant_name: str
    items_total: int
    delivery_fee: int
    delivery_fee_per_person: int = 0
    grand_total: int
    eta_minutes: int
    payment_method: str = "cod"
    over_budget: bool
    budget_warning: str | None = None
    allergen_warnings: list[str] = Field(default_factory=list)
    per_person_totals: list[GroupMemberShareOut] = Field(default_factory=list)
    requires_high_value_confirmation: bool
    address_missing: bool
    mobile_missing: bool
    city_mismatch: bool = False
    expires_at: datetime


class GroupPlaceConfirmResponse(BaseModel):
    mode: Literal["placed"] = "placed"
    code: str
    status: str
    order: GroupOrderSummaryOut
