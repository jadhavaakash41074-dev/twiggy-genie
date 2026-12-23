from pydantic import BaseModel, ConfigDict, EmailStr, Field


class SignupRequest(BaseModel):
    email: EmailStr
    password: str
    name: str
    city: str | None = None
    diet: str | None = None
    allergens: list[str] = Field(default_factory=list)
    budget: int | None = Field(default=None, gt=0)
    address: str | None = None


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: EmailStr
    name: str
    city: str | None = None
    diet: str | None = None
    allergens: list[str]
    budget: int | None = None
    address: str | None = None
