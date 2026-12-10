"""Guard: public routes must not expose stored boundary geometry (BBA1-5274).

The guard walks every public operation in the standalone public OpenAPI
document. It follows every $ref (schemas, reusable responses, and path items)
by full JSON pointer. It fails loudly on any ref it cannot resolve. For each
response, it flags a geometry property (geometry_json, geometry, coordinates)
or a GeoJSON geometry type, and it records where the geometry sits.

An exposure key is (method, path, status, component, pointer). The component is
the $ref target that owns the schema, or "<inline>" for a schema written in
place. The pointer is the JSON pointer of the geometry field inside that
component. A new field, status, method, or path therefore fails the test even
when the same route already has a known exposure.

KNOWN_GEOMETRY_EXPOSURES lists the exposures that already exist on main. They
are not approved for new use. BBA1-5274 does not remove them. Removing them
needs a separate ticket.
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

PUBLIC_PREFIX = "/public/v1"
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
HTTP_METHODS = frozenset({"get", "put", "post", "delete", "options", "head", "patch", "trace"})
MAX_REF_CHAIN = 32
INLINE = "<inline>"

Exposure = tuple[str, str, str, str, str]


class OpenAPIResolutionError(AssertionError):
    """A $ref in the export cannot be followed. The guard fails instead of skipping it."""


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _resolve_ref(document: dict[str, Any], ref: str) -> Any:
    if not ref.startswith("#/"):
        raise OpenAPIResolutionError(f"unsupported non-local $ref: {ref!r}")
    node: Any = document
    for raw in ref[2:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and token in node:
            node = node[token]
        elif isinstance(node, list) and token.isdigit() and int(token) < len(node):
            node = node[int(token)]
        else:
            raise OpenAPIResolutionError(f"unresolved $ref {ref!r}: no member {token!r}")
    return node


def _deref(document: dict[str, Any], node: Any) -> Any:
    """Follow $ref links on a response or path item (not on schema hits)."""
    for _ in range(MAX_REF_CHAIN):
        if isinstance(node, dict) and isinstance(node.get("$ref"), str):
            node = _resolve_ref(document, node["$ref"])
        else:
            return node
    raise OpenAPIResolutionError("$ref chain is too deep or cyclic")


def _is_geojson_type(document: dict[str, Any], node: Any, depth: int = 0) -> bool:
    """True when a schema node is, or can only be, a GeoJSON geometry type."""
    if depth > MAX_REF_CHAIN:
        raise OpenAPIResolutionError("schema nesting too deep while checking GeoJSON type")
    node = _deref(document, node)
    if not isinstance(node, dict):
        return False
    values: list[Any] = []
    if "const" in node:
        values.append(node["const"])
    if isinstance(node.get("enum"), list):
        values.extend(node["enum"])
    if any(isinstance(value, str) and value in GEOJSON_TYPES for value in values):
        return True
    for key in ("allOf", "anyOf", "oneOf"):
        for option in node.get(key) or []:
            if _is_geojson_type(document, option, depth + 1):
                return True
    return False


def _scan_schema(
    document: dict[str, Any],
    node: Any,
    component: str,
    pointer: str,
    hits: set[tuple[str, str]],
    pending: list[str],
) -> None:
    """Record geometry hits in one schema. Queue every $ref target it reaches."""
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            pending.append(ref)
            return
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                for name, sub in value.items():
                    if name in GEOMETRY_PROPERTY_NAMES:
                        hits.add((component, f"{pointer}/properties/{_escape(name)}"))
                if _is_geojson_type(document, value.get("type")):
                    hits.add((component, f"{pointer}/properties/type"))
                for name, sub in value.items():
                    _scan_schema(
                        document,
                        sub,
                        component,
                        f"{pointer}/properties/{_escape(name)}",
                        hits,
                        pending,
                    )
            else:
                _scan_schema(document, value, component, f"{pointer}/{_escape(key)}", hits, pending)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _scan_schema(document, value, component, f"{pointer}/{index}", hits, pending)


def find_geometry_exposures(document: dict[str, Any]) -> set[Exposure]:
    """Return every (method, path, status, component, pointer) that can carry geometry."""
    exposures: set[Exposure] = set()
    for path, raw_item in (document.get("paths") or {}).items():
        item = _deref(document, raw_item)
        if not isinstance(item, dict):
            continue
        for method, operation in item.items():
            if method not in HTTP_METHODS or not isinstance(operation, dict):
                continue
            for status, raw_response in (operation.get("responses") or {}).items():
                response = _deref(document, raw_response)
                if not isinstance(response, dict):
                    continue
                hits: set[tuple[str, str]] = set()
                pending: list[str] = []
                for media in (response.get("content") or {}).values():
                    if isinstance(media, dict) and "schema" in media:
                        _scan_schema(document, media["schema"], INLINE, "", hits, pending)
                seen: set[str] = set()
                while pending:
                    ref = pending.pop()
                    if ref in seen:
                        continue
                    seen.add(ref)
                    _scan_schema(document, _resolve_ref(document, ref), ref, "", hits, pending)
                for component, pointer in hits:
                    exposures.add((method, path, status, component, pointer))
    return exposures


def compare_exposures(document: dict[str, Any]) -> tuple[set[Exposure], set[Exposure]]:
    """Return (unexpected, stale) exposures compared with the known list."""
    found = find_geometry_exposures(document)
    return found - KNOWN_GEOMETRY_EXPOSURES, KNOWN_GEOMETRY_EXPOSURES - found


def find_undocumented_public_routes(app: Any, document: dict[str, Any]) -> set[tuple[str, str]]:
    """Return (method, path) pairs that the app serves under /public/v1 but the export lacks."""
    from fastapi.routing import APIRoute

    documented = document.get("paths") or {}
    missing: set[tuple[str, str]] = set()
    for route in app.routes:
        path = getattr(route, "path", "")
        if not path.startswith(PUBLIC_PREFIX):
            continue
        if not isinstance(route, APIRoute):
            missing.add(("<non-APIRoute>", path))
            continue
        for method in route.methods:
            method = method.lower()
            if method in {"head", "options"}:
                continue
            if not route.include_in_schema or method not in (documented.get(path) or {}):
                missing.add((method.upper(), path))
    return missing


# Known exposures already served on main, one entry per (method, path, status,
# component, pointer). None is approved for new use. BBA1-5274 does not remove them.
KNOWN_GEOMETRY_EXPOSURES: frozenset[Exposure] = frozenset(
    {
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/locations/",
            "200",
            "#/components/schemas/PublicLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/locations/geo-search",
            "200",
            "#/components/schemas/PublicLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/locations/search",
            "200",
            "#/components/schemas/PublicLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/locations/{location_id}",
            "200",
            "#/components/schemas/PublicLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/articles/{article_id}/locations",
            "200",
            "#/components/schemas/PublicArticleLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/articles/geo-search",
            "200",
            "#/components/schemas/PublicArticleLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/articles/geo-cells/{h3_cell}",
            "200",
            "#/components/schemas/PublicArticleLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "post",
            "/public/v1/projects/{project_slug}/articles/geo-cells/query",
            "200",
            "#/components/schemas/PublicArticleLocationOut",
            "/properties/geometry_json",
        ),
    }
)


def test_public_routes_expose_only_known_geometry() -> None:
    document = export_public_openapi.export_public_openapi()
    unexpected, stale = compare_exposures(document)

    assert not unexpected, (
        "New public geometry exposure (not on the known list; BBA1-5274 guard): "
        f"{sorted(unexpected)}"
    )
    assert not stale, (
        "KNOWN_GEOMETRY_EXPOSURES lists an exposure that no longer exists; "
        f"remove it from the list: {sorted(stale)}"
    )


def test_export_covers_every_registered_public_route() -> None:
    from core_api.main import app as core_app

    document = export_public_openapi.export_public_openapi()
    missing = find_undocumented_public_routes(core_app, document)
    # The export omits its own schema route by design.
    missing.discard(("GET", f"{PUBLIC_PREFIX}/openapi.json"))
    assert not missing, (
        f"public routes served by the app but absent from the export: {sorted(missing)}"
    )


def _document(
    paths: dict[str, Any],
    schemas: dict[str, Any] | None = None,
    responses: dict[str, Any] | None = None,
) -> dict[str, Any]:
    components: dict[str, Any] = {"schemas": schemas or {}}
    if responses is not None:
        components["responses"] = responses
    return {"paths": paths, "components": components}


def _json_response(schema: dict[str, Any]) -> dict[str, Any]:
    return {"content": {"application/json": {"schema": schema}}}


def test_guard_flags_known_bad_geometry_response() -> None:
    """Known-bad case: a new public route returns geometry_json."""
    document = _document(
        {
            "/public/v1/projects/{project_slug}/boundaries/{boundary_id}": {
                "get": {
                    "responses": {
                        "200": _json_response({"$ref": "#/components/schemas/BoundaryOut"})
                    }
                }
            }
        },
        {
            "BoundaryOut": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "geometry_json": {"type": "object"}},
            }
        },
    )

    assert find_geometry_exposures(document) == {
        (
            "get",
            "/public/v1/projects/{project_slug}/boundaries/{boundary_id}",
            "200",
            "#/components/schemas/BoundaryOut",
            "/properties/geometry_json",
        )
    }


def test_guard_flags_geojson_type_under_other_name() -> None:
    """Known-bad case: boundary shape under a name other than geometry_json."""
    document = _document(
        {
            "/public/v1/x": {
                "get": {
                    "responses": {"200": _json_response({"$ref": "#/components/schemas/Shape"})}
                }
            }
        },
        {
            "Shape": {
                "type": "object",
                "properties": {
                    "shape": {"type": "object", "properties": {"type": {"enum": ["Polygon"]}}}
                },
            }
        },
    )

    assert find_geometry_exposures(document) == {
        (
            "get",
            "/public/v1/x",
            "200",
            "#/components/schemas/Shape",
            "/properties/shape/properties/type",
        )
    }


def test_guard_flags_geojson_type_given_by_const_or_ref() -> None:
    """Known-bad case: GeoJSON type set by const, or by a $ref to an enum component."""
    document = _document(
        {
            "/public/v1/const": {
                "get": {
                    "responses": {
                        "200": _json_response({"$ref": "#/components/schemas/ConstShape"})
                    }
                }
            },
            "/public/v1/ref": {
                "get": {
                    "responses": {"200": _json_response({"$ref": "#/components/schemas/RefShape"})}
                }
            },
        },
        {
            "ConstShape": {"type": "object", "properties": {"type": {"const": "MultiPolygon"}}},
            "GeoType": {"type": "string", "enum": ["Point", "Polygon"]},
            "RefShape": {
                "type": "object",
                "properties": {"type": {"$ref": "#/components/schemas/GeoType"}},
            },
        },
    )

    found = find_geometry_exposures(document)
    assert {path for _, path, _, _, _ in found} == {"/public/v1/const", "/public/v1/ref"}


def test_guard_follows_reusable_response_ref() -> None:
    """Known-bad case: the response is a $ref to components/responses."""
    document = _document(
        {
            "/public/v1/r": {
                "get": {"responses": {"200": {"$ref": "#/components/responses/Boundary"}}}
            }
        },
        responses={
            "Boundary": _json_response(
                {"type": "object", "properties": {"geometry": {"type": "object"}}}
            )
        },
    )

    assert find_geometry_exposures(document) == {
        ("get", "/public/v1/r", "200", INLINE, "/properties/geometry")
    }


def test_guard_follows_path_item_ref() -> None:
    """Known-bad case: a path item written as $ref to another path item."""
    document = _document(
        {
            "/public/v1/alias": {"$ref": "#/paths/~1public~1v1~1target"},
            "/public/v1/target": {
                "get": {
                    "responses": {
                        "200": _json_response({"$ref": "#/components/schemas/BoundaryOut"})
                    }
                }
            },
        },
        {"BoundaryOut": {"type": "object", "properties": {"coordinates": {"type": "array"}}}},
    )

    found = find_geometry_exposures(document)
    assert (
        "get",
        "/public/v1/alias",
        "200",
        "#/components/schemas/BoundaryOut",
        "/properties/coordinates",
    ) in found
    assert (
        "get",
        "/public/v1/target",
        "200",
        "#/components/schemas/BoundaryOut",
        "/properties/coordinates",
    ) in found


def test_guard_resolves_refs_by_full_pointer_not_last_segment() -> None:
    """Known-bad case: the ref targets a nested member, not a whole component.

    The old resolver used the last path segment (shape) as a component name, so it
    never reached this member and skipped it without any error.
    """
    document = _document(
        {
            "/public/v1/p": {
                "get": {
                    "responses": {
                        "200": _json_response(
                            {"$ref": "#/components/schemas/Holder/properties/shape"}
                        )
                    }
                }
            }
        },
        {
            "Holder": {
                "type": "object",
                "properties": {
                    "shape": {"type": "object", "properties": {"geometry_json": {"type": "object"}}}
                },
            }
        },
    )

    assert find_geometry_exposures(document) == {
        (
            "get",
            "/public/v1/p",
            "200",
            "#/components/schemas/Holder/properties/shape",
            "/properties/geometry_json",
        )
    }


def test_guard_fails_loudly_on_unresolved_ref() -> None:
    """A ref that does not resolve must raise, never pass silently."""
    document = _document(
        {
            "/public/v1/m": {
                "get": {
                    "responses": {"200": _json_response({"$ref": "#/components/schemas/Missing"})}
                }
            }
        },
    )

    try:
        find_geometry_exposures(document)
    except OpenAPIResolutionError as exc:
        assert "Missing" in str(exc)
    else:
        raise AssertionError("unresolved $ref was skipped silently")


def test_new_exposure_on_allowed_route_fails() -> None:
    """Finer key: a new status or new field on an already-known route is unexpected."""
    real = export_public_openapi.export_public_openapi()
    known_route = "/public/v1/projects/{project_slug}/locations/"

    added_status = export_public_openapi.export_public_openapi()
    added_status["paths"][known_route]["get"]["responses"]["201"] = _json_response(
        {"$ref": "#/components/schemas/PublicLocationOut"}
    )
    unexpected, _ = compare_exposures(added_status)
    assert any(key[0:3] == ("get", known_route, "201") for key in unexpected)

    added_field = export_public_openapi.export_public_openapi()
    added_field["components"]["schemas"]["PublicLocationOut"]["properties"]["geometry"] = {
        "type": "object"
    }
    unexpected, _ = compare_exposures(added_field)
    assert any(
        key[3:] == ("#/components/schemas/PublicLocationOut", "/properties/geometry")
        for key in unexpected
    )

    assert compare_exposures(real)[0] == set()


def test_guard_flags_public_route_missing_from_export() -> None:
    """Known-bad case: a public route the export cannot see is reported."""
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/public/v1/hidden", include_in_schema=False)
    def hidden() -> dict[str, str]:
        return {}

    assert find_undocumented_public_routes(app, {"paths": {}}) == {("GET", "/public/v1/hidden")}


def test_export_completeness_check_passes_when_documented() -> None:
    """Control: a documented public route is not reported."""
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/public/v1/shown")
    def shown() -> dict[str, str]:
        return {}

    assert find_undocumented_public_routes(app, app.openapi()) == set()


def test_stale_known_exposure_is_reported() -> None:
    """Control: an allowlist entry whose route no longer exposes geometry is reported."""
    document = export_public_openapi.export_public_openapi()
    del document["paths"]["/public/v1/projects/{project_slug}/locations/search"]

    unexpected, stale = compare_exposures(document)
    assert unexpected == set()
    assert stale == {
        (
            "get",
            "/public/v1/projects/{project_slug}/locations/search",
            "200",
            "#/components/schemas/PublicLocationOut",
            "/properties/geometry_json",
        )
    }
