import logging
from collections.abc import Sequence

from fastapi import HTTPException, status

logger = logging.getLogger(__name__)


DIET_INPUT_MAP: dict[str, str] = {
    "veg": "veg",
    "vegetarian": "veg",
    "pure veg": "veg",
    "pure-veg": "veg",
    "pure_veg": "veg",
    "jain": "jain",
    "egg": "eggetarian",
    "eggetarian": "eggetarian",
    "nonveg": "nonveg",
    "non veg": "nonveg",
    "non-veg": "nonveg",
    "non_veg": "nonveg",
}

DIET_ALIASES = {
    "eggetarian": "egg",
    "non-veg": "nonveg",
    "non_veg": "nonveg",
}

ALLERGEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "groundnut": ("peanut",),
    "groundnuts": ("peanut",),
    "peanut": ("peanut",),
    "peanuts": ("peanut",),
    "milk": ("dairy",),
    "curd": ("dairy",),
    "dahi": ("dairy",),
    "paneer": ("dairy",),
    "cheese": ("dairy",),
    "butter": ("dairy",),
    "ghee": ("dairy",),
    "cream": ("dairy",),
    "dairy": ("dairy",),
    "nut": ("tree_nut", "peanut"),
    "nuts": ("tree_nut", "peanut"),
    "tree_nut": ("tree_nut",),
    "tree_nuts": ("tree_nut",),
    "treenut": ("tree_nut",),
    "treenuts": ("tree_nut",),
    "almond": ("tree_nut",),
    "almonds": ("tree_nut",),
    "cashew": ("tree_nut",),
    "cashews": ("tree_nut",),
    "walnut": ("tree_nut",),
    "walnuts": ("tree_nut",),
    "soya": ("soy",),
    "soy": ("soy",),
    "soybean": ("soy",),
    "soybeans": ("soy",),
    "tofu": ("soy",),
    "wheat": ("gluten",),
    "maida": ("gluten",),
    "gluten": ("gluten",),
    "prawn": ("shellfish",),
    "prawns": ("shellfish",),
    "shrimp": ("shellfish",),
    "shrimps": ("shellfish",),
    "crab": ("shellfish",),
    "crabs": ("shellfish",),
    "lobster": ("shellfish",),
    "shellfish": ("shellfish",),
    "anda": ("egg",),
    "egg": ("egg",),
    "eggs": ("egg",),
}


def validate_diet_input(user_diet: str | None) -> str | None:
    """Validate and normalize user-supplied diet to veg/jain/eggetarian/nonveg.

    Raises ValueError on truly unknown diet values.
    """
    if user_diet is None:
        return None
    cleaned = " ".join(str(user_diet).strip().lower().split())
    if not cleaned:
        return None
    canonical = DIET_INPUT_MAP.get(cleaned)
    if canonical is None:
        raise ValueError(
            f"Invalid diet '{user_diet}'. Allowed values: veg, jain, eggetarian, nonveg."
        )
    return canonical


def normalize_diet(user_diet: str | None) -> str | None:
    """Lowercase, strip whitespace, and normalize known diet aliases for checks."""
    if not user_diet or not user_diet.strip():
        return None
    diet = " ".join(user_diet.strip().lower().split())
    if diet in ("vegetarian", "pure veg", "pure-veg", "pure_veg"):
        return "veg"
    if diet == "non veg":
        return "nonveg"
    return DIET_ALIASES.get(diet, diet)


def normalize_allergen(value: str) -> str:
    """Lowercase, strip whitespace, map primary synonym, or keep unknown verbatim."""
    raw = " ".join(value.strip().lower().split())
    if not raw:
        return ""
    if raw in ALLERGEN_SYNONYMS:
        return ALLERGEN_SYNONYMS[raw][0]
    singular = raw[:-1] if len(raw) > 3 and raw.endswith("s") else raw
    if singular in ALLERGEN_SYNONYMS:
        return ALLERGEN_SYNONYMS[singular][0]
    return raw


def expand_allergen_set(items: Sequence[str] | None) -> set[str]:
    """Expand allergens using synonyms (e.g. 'nuts' -> {'tree_nut', 'peanut'}), never dropping unknowns."""
    out: set[str] = set()
    for item in items or []:
        if not item or not str(item).strip():
            continue
        raw = " ".join(str(item).strip().lower().split())
        if raw in ALLERGEN_SYNONYMS:
            out.update(ALLERGEN_SYNONYMS[raw])
            continue
        singular = raw[:-1] if len(raw) > 3 and raw.endswith("s") else raw
        if singular in ALLERGEN_SYNONYMS:
            out.update(ALLERGEN_SYNONYMS[singular])
            continue
        out.add(raw)
        if singular != raw:
            out.add(singular)
    return out


def normalize_allergen_list(items: Sequence[str] | None) -> list[str]:
    """Normalize profile allergens for storage (preserving unknown allergens, deduped)."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for item in items or []:
        if not item or not str(item).strip():
            continue
        raw = " ".join(str(item).strip().lower().split())
        mapped = ALLERGEN_SYNONYMS.get(raw)
        if mapped is None:
            singular = raw[:-1] if len(raw) > 3 and raw.endswith("s") else raw
            mapped = ALLERGEN_SYNONYMS.get(singular, (raw,))
        for val in mapped:
            if val and val not in seen_set:
                seen_set.add(val)
                seen.append(val)
    return seen


def check_diet(
    user_diet: str | None,
    dish_veg_type: str,
    dish_jain_friendly: bool,
) -> None:
    diet = normalize_diet(user_diet)
    if diet is None:
        return

    veg_type = (dish_veg_type or "").strip().lower()

    if diet == "veg":
        if veg_type != "veg":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Diet violation: user diet is 'veg' but dish is '{dish_veg_type}'",
            )
    elif diet == "egg":
        if veg_type not in ("veg", "egg"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Diet violation: user diet is 'egg' but dish is '{dish_veg_type}'",
            )
    elif diet == "jain":
        if veg_type != "veg" or not dish_jain_friendly:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Diet violation: user diet is 'jain' but dish is "
                    f"veg_type='{dish_veg_type}' and jain_friendly={dish_jain_friendly}"
                ),
            )
    elif diet == "nonveg":
        return
    else:
        # Defense in depth: FAIL CLOSED on unknown stored diet (block non-veg dishes).
        logger.warning("Unknown user_diet value %r; failing closed (blocking non-veg)", user_diet)
        if veg_type != "veg":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Diet violation: unknown diet '{user_diet}' blocks non-veg dish '{dish_veg_type}'",
            )


def check_allergens(
    user_allergens: Sequence[str] | None,
    dish_allergens: Sequence[str] | None,
) -> None:
    user_set = expand_allergen_set(user_allergens)
    dish_set = expand_allergen_set(dish_allergens)
    matched = sorted(user_set & dish_set)
    if matched:
        joined = ", ".join(matched)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Allergen violation: dish contains restricted allergen(s): {joined}",
        )


def check_restaurant_open(restaurant) -> None:
    if not restaurant.is_open:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Restaurant is currently closed",
        )


def check_city(user_city: str | None, restaurant_city: str) -> None:
    if not user_city or not user_city.strip():
        return
    if restaurant_city.strip().lower() != user_city.strip().lower():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Restaurant is in {restaurant_city} but your city is {user_city}",
        )


def check_budget(
    total: int,
    budget: int | None,
    confirm_high_value: bool = False,
) -> None:
    if budget is not None and total > budget:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Budget violation: order total Rs {total} exceeds budget of Rs {budget}",
        )
    if total > 2000 and not confirm_high_value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Order total Rs {total} is above Rs 2000 and requires "
                f"explicit confirmation"
            ),
        )


def get_dish_unsafe_reason(
    user_diet: str | None,
    user_allergens: Sequence[str] | None,
    dish_veg_type: str,
    dish_jain_friendly: bool,
    dish_allergens: Sequence[str] | None,
) -> str | None:
    """Return combined human-readable violation reasons, or None if dish is safe."""
    reasons: list[str] = []
    try:
        check_diet(user_diet, dish_veg_type, dish_jain_friendly)
    except HTTPException as exc:
        reasons.append(str(exc.detail))
    try:
        check_allergens(user_allergens, dish_allergens)
    except HTTPException as exc:
        reasons.append(str(exc.detail))
    return "; ".join(reasons) if reasons else None
