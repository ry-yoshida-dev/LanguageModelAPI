from collections.abc import Mapping
from typing import cast


def strict_schema(schema: Mapping[str, object]) -> dict[str, object]:
    """
    Rewrite a JSON Schema into the form strict output needs, such that what follows it follows the original too.

    Every property of an object becomes required and others are forbidden, defaults go, and a ``$ref`` stands alone.

    Parameters
    ----------
    schema : Mapping[str, object]
        The schema, such as ``model_json_schema()`` of a Pydantic model.

    Returns
    -------
    dict[str, object]
        The new schema.
    """
    if "$ref" in schema:
        # A root that is a reference brings its definitions.
        return {key: _strict_value(key, value) for key, value in schema.items() if key in ("$ref", "$defs")}
    strict: dict[str, object] = {key: _strict_value(key, value) for key, value in schema.items() if key != "default"}
    properties: object = schema.get("properties")
    if isinstance(properties, Mapping):
        strict["required"] = list(cast("Mapping[str, object]", properties))
        strict["additionalProperties"] = False
    return strict


def _strict_value(key: str, value: object) -> object:
    match key, value:
        case "properties" | "$defs" | "definitions", Mapping():
            schemas = cast("Mapping[str, Mapping[str, object]]", value)
            return {name: strict_schema(schema) for name, schema in schemas.items()}
        case "anyOf" | "oneOf" | "allOf" | "prefixItems", list():
            return [strict_schema(schema) for schema in cast("list[Mapping[str, object]]", value)]
        case "items", Mapping():
            return strict_schema(cast("Mapping[str, object]", value))
        case _:
            return value
