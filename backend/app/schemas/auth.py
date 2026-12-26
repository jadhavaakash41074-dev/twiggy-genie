import re

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

_INDIAN_MOBILE_RE = re.compile(r"^[6-9]\d{9}$")
_PLACEHOLDER_NAMES = frozenset({"guest", "eval user", "eval runner user"})
_DELIVERY_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z\s]+$")


def is_missing_delivery_name(value: str | None) -> bool:
    if value is None:
        return True
    cleaned = " ".join(value.strip().split())
    if not cleaned:
        return True
    return cleaned.lower() in _PLACEHOLDER_NAMES


def normalize_delivery_name(value: str | None) -> str:
    if value is None:
        raise ValueError(
            "Invalid name: must be at least 2 characters and contain only letters and spaces"
        )
    cleaned = " ".join(value.strip().split())
    if len(cleaned) < 2 or not _DELIVERY_NAME_RE.fullmatch(cleaned):
        raise ValueError(
            "Invalid name: must be at least 2 characters and contain only letters and spaces"
        )
    if cleaned.lower() in _PLACEHOLDER_NAMES:
        raise ValueError(
            "Invalid name: please provide your real full name"
        )
    return cleaned


def normalize_indian_mobile(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r"[\s\-]+", "", value.strip())
    if not cleaned:
        return None
    if cleaned.startswith("+91"):
        cleaned = cleaned[3:]
    elif cleaned.startswith("91") and len(cleaned) == 12:
        cleaned = cleaned[2:]
    if not _INDIAN_MOBILE_RE.fullmatch(cleaned):
        raise ValueError(
            "Invalid mobile number: must be a 10-digit Indian mobile number starting with 6-9"
        )
    return cleaned


class SignupRequest(BaseModel):
    email: EmailStr
    password: str
    name: str
    city: str | None = None
    diet: str | None = None
    allergens: list[str] = Field(default_factory=list)
    budget: int | None = Field(default=None, gt=0)
    address: str | None = None
    mobile: str | None = None

    @field_validator("mobile")
    @classmethod
    def validate_mobile(cls, value: str | None) -> str | None:
        return normalize_indian_mobile(value)


class ProfileUpdateRequest(BaseModel):
    name: str | None = None
    city: str | None = None
    diet: str | None = None
    allergens: list[str] | None = None
    budget: int | None = Field(default=None, gt=0)
    address: str | None = None
    mobile: str | None = None

    @field_validator("mobile")
    @classmethod
    def validate_mobile(cls, value: str | None) -> str | None:
        return normalize_indian_mobile(value)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    name: str
    city: str | None = None
    diet: str | None = None
    allergens: list[str]
    budget: int | None = None
    address: str | None = None
    mobile: str | None = None
