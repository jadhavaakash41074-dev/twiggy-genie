from pydantic import BaseModel, ConfigDict, Field


class RestaurantOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    city: str
    cuisine: str
    description: str
    rating: float
    is_open: bool
    open_hours: str
    price_band: int
    lat: float
    lng: float
    distance_km: float | None = None
    eta_minutes: int


class DishOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    restaurant_id: str
    name: str
    veg_type: str
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    price: int
    prep_minutes: int
    rating: float
    eta_minutes: int | None = None
    unsafe_reason: str | None = None
    over_budget: bool = False


class CartAddRequest(BaseModel):
    dish_id: str
    quantity: int = Field(default=1, ge=0)
    replace_cart: bool = False


class CartSetQuantityRequest(BaseModel):
    quantity: int = Field(..., ge=0)


class CartItemOut(BaseModel):
    dish_id: str
    name: str
    quantity: int
    price: int
    line_total: int
    restaurant_id: str


class CartOut(BaseModel):
    items: list[CartItemOut]
    total: int
    subtotal: int = 0
    item_count: int = 0
    restaurant_id: str | None = None
    restaurant_name: str | None = None
