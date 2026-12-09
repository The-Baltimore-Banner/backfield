"""Guard: public routes must not expose stored boundary geometry (BBA1-5274).

The guard walks every public operation in the standalone public OpenAPI
document, follows $ref links to every reachable component schema, and flags
any schema that exposes a geometry property (geometry_json, geometry,
coordinates) or a GeoJSON geometry type.

KNOWN_GEOMETRY_EXPOSURES lists the exposures that already exist on main. They
are not approved for new use. BBA1-5274 does not remove them. Removing them
needs a separate ticket. A new exposure, on any path or schema not listed
here, fails this test.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_public_openapi.py"
_SPEC = importlib.util.spec_from_file_location("export_public_openapi", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
export_public_openapi = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(export_public_openapi)

GEOMETRY_PROPERTY_NAMES = frozenset({"geometry_json", "geometry", "coordinates"})
GEOJSON_TYPES = frozenset(
    {
        "Point",
        "MultiPoint",
        "LineString",
        "MultiLineString",
        "Polygon",
        "MultiPolygon",
        "GeometryCollection",
    }
)

# (public path, component schema) pairs that already return stored geometry.
# Every entry is a known exposure. None is approved for new use. BBA1-5274
# does not remove them; removing them needs a separate ticket.
KNOWN_GEOMETRY_EXPOSURES: frozenset[tuple[str, str]] = frozenset(
    {
        # Known exposure: PublicLocationOut.geometry_json from stored canonical rows.
        ("/public/v1/projects/{project_slug}/locations/", "PublicLocationOut"),
        # Known exposure: PublicLocationOut.geometry_json from stored canonical rows.
        ("/public/v1/projects/{project_slug}/locations/geo-search", "PublicLocationOut"),
        # Known exposure: PublicLocationOut.geometry_json from stored canonical rows.
        ("/public/v1/projects/{project_slug}/locations/search", "PublicLocationOut"),
        # Known exposure: PublicLocationOut.geometry_json from stored canonical rows.
        ("/public/v1/projects/{project_slug}/locations/{location_id}", "PublicLocationOut"),
        # Known exposure: PublicArticleLocationOut.geometry_json from stored mention locations.
        (
            "/public/v1/projects/{project_slug}/articles/{article_id}/locations",
            "PublicArticleLocationOut",
        ),
        # Known exposure: PublicArticleLocationOut.geometry_json from stored mention locations.
        ("/public/v1/projects/{project_slug}/articles/geo-search", "PublicArticleLocationOut"),
        # Known exposure: PublicArticleLocationOut.geometry_json from stored mention locations.
        (
            "/public/v1/projects/{project_slug}/articles/geo-cells/{h3_cell}",
            "PublicArticleLocationOut",
        ),
        # Known exposure: PublicArticleLocationOut.geometry_json from stored mention locations.
        ("/public/v1/projects/{project_slug}/articles/geo-cells/query", "PublicArticleLocationOut"),
    }
)


def _schema_refs(value: Any) -> set[str]:
    refs: set[str] = set()
    if isinstance(value, dict):
        ref = value.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
            refs.add(ref.rsplit("/", 1)[-1])
        for nested in value.values():
            refs.update(_schema_refs(nested))
    elif isinstance(value, list):
        for nested in value:
            refs.update(_schema_refs(nested))
    return refs


def _reachable(roots: set[str], schemas: dict[str, Any]) -> set[str]:
    pending = list(roots)
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name in seen or name not in schemas:
            continue
        seen.add(name)
        pending.extend(_schema_refs(schemas[name]) - seen)
    return seen


def _has_geometry(node: Any) -> bool:
    """Return True if a schema node (not following $ref) exposes geometry."""
    if isinstance(node, dict):
        properties = node.get("properties")
        if isinstance(properties, dict) and GEOMETRY_PROPERTY_NAMES & set(properties):
            return True
        if isinstance(properties, dict):
            type_prop = properties.get("type")
            if isinstance(type_prop, dict):
                enum = type_prop.get("enum") or []
                if GEOJSON_TYPES & set(enum):
                    return True
        return any(_has_geometry(value) for value in node.values())
    if isinstance(node, list):
        return any(_has_geometry(value) for value in node)
    return False


def find_geometry_exposures(document: dict[str, Any]) -> set[tuple[str, str]]:
    """Return (path, schema) pairs where a public operation can return geometry."""
    schemas = (document.get("components") or {}).get("schemas") or {}
    exposures: set[tuple[str, str]] = set()
    for path, item in (document.get("paths") or {}).items():
        for operation in item.values():
            if not isinstance(operation, dict):
                continue
            responses = operation.get("responses") or {}
            for name in _reachable(_schema_refs(responses), schemas):
                if _has_geometry(schemas[name]):
                    exposures.add((path, name))
            if _has_geometry(responses):
                exposures.add((path, "<inline response schema>"))
    return exposures


def test_public_routes_expose_only_known_geometry() -> None:
    document = export_public_openapi.export_public_openapi()
    found = find_geometry_exposures(document)

    unexpected = found - KNOWN_GEOMETRY_EXPOSURES
    assert not unexpected, (
        "New public geometry exposure (not on the known list; BBA1-5274 guard): "
        f"{sorted(unexpected)}"
    )

    stale = KNOWN_GEOMETRY_EXPOSURES - found
    assert not stale, (
        "KNOWN_GEOMETRY_EXPOSURES lists an exposure that no longer exists; "
        f"remove it from the list: {sorted(stale)}"
    )


def test_guard_flags_known_bad_geometry_response() -> None:
    """Known-bad case: a new public route returns geometry_json."""
    document = {
        "paths": {
            "/public/v1/projects/{project_slug}/boundaries/{boundary_id}": {
                "get": {
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/BoundaryOut"}
                                }
                            }
                        }
                    }
                }
            }
        },
        "components": {
            "schemas": {
                "BoundaryOut": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "geometry_json": {"type": "object"}},
                }
            }
        },
    }

    assert find_geometry_exposures(document) == {
        ("/public/v1/projects/{project_slug}/boundaries/{boundary_id}", "BoundaryOut")
    }


def test_guard_flags_geojson_type_under_other_name() -> None:
    """Known-bad case: boundary shape under a name other than geometry_json."""
    document = {
        "paths": {
            "/public/v1/x": {
                "get": {
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/Shape"}
                                }
                            }
                        }
                    }
                }
            }
        },
        "components": {
            "schemas": {
                "Shape": {
                    "type": "object",
                    "properties": {
                        "shape": {
                            "type": "object",
                            "properties": {"type": {"enum": ["Polygon"]}},
                        }
                    },
                }
            }
        },
    }

    assert find_geometry_exposures(document) == {("/public/v1/x", "Shape")}
