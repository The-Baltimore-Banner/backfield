"""Guard: public routes must not expose stored boundary geometry (BBA1-5274).

The guard walks every public operation in the standalone public OpenAPI
document. For each response it follows $ref links in the response content
schemas, in reusable responses, and in path items, by full JSON pointer. It
scans sibling keys next to a $ref. It fails loudly on any ref it cannot resolve,
including a ref whose target is a scalar. For each response it flags a geometry
property (geometry_json, geometry, coordinates) or a GeoJSON geometry type, and
it records where the geometry sits.

It scans response headers too: the schema and content schemas of each header
object are walked like a response body, at locations such as
"/headers/<name>/schema". It does not visit links, callbacks, or request bodies.
The export emits no geometry in those places. A test pins that the export has no
links or callbacks, so this claim fails if that changes.

A $ref on a response or header object may carry only summary and description
next to it. Any other sibling key fails loudly, because OpenAPI 3.1 ignores it.

Name-based recognition cannot see a geometry name that appears only as a
patternProperties key. So the guard fails loudly on any patternProperties keyword
instead of passing it. The export does not use patternProperties, and a test pins
that the real document has none.

An exposure key is (method, path, status, occurrence, component, pointer).
The occurrence is the response location where the component enters the
response, for example "/content/application~1json/schema". The component is the
$ref target that owns the schema, or "<inline>" for a schema written in place.
The pointer is the JSON pointer of the geometry field inside that component. A
second reference to a known component, at a new location, is a new exposure.
A new field, status, method, or path also fails the test, even when the same
route already has a known exposure.

KNOWN_GEOMETRY_EXPOSURES lists the exposures that already exist on main. They
are not approved for new use. BBA1-5274 does not remove them. Removing them
needs a separate ticket.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest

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
# Response location of a 200 JSON schema. Every known exposure enters here.
OCC_ROOT = "/content/application~1json/schema"
# Response location of a list item. The export's paginated routes reach their
# geometry component here, through the PaginatedResponse component.
OCC_ITEM = OCC_ROOT + "/properties/items/items"

Exposure = tuple[str, str, str, str, str, str]


class OpenAPIResolutionError(AssertionError):
    """A $ref in the export cannot be followed. The guard fails instead of skipping it."""


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _resolve_ref(document: dict[str, Any], ref: str) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise OpenAPIResolutionError(f"unsupported non-local $ref: {ref!r}")
    # RFC 6901 section 6: the URI fragment is percent-decoded first, then the JSON
    # pointer is split on "/", then each token is unescaped (~1 before ~0).
    pointer = unquote(ref[1:])
    node: Any = document
    for raw in pointer.split("/")[1:]:
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and token in node:
            node = node[token]
        elif isinstance(node, list) and token.isdigit() and int(token) < len(node):
            node = node[int(token)]
        else:
            raise OpenAPIResolutionError(f"unresolved $ref {ref!r}: no member {token!r}")
    if not isinstance(node, dict):
        raise OpenAPIResolutionError(
            f"unsupported $ref target {ref!r}: a scalar or list target cannot hold a schema"
        )
    return node


REFERENCE_SIBLINGS = frozenset({"summary", "description"})


def _deref(document: dict[str, Any], node: Any) -> Any:
    """Follow $ref links on a response or header object (not on schema hits).

    A Reference Object in OpenAPI 3.1 may carry only summary and description next
    to $ref. Any other sibling is ignored by the spec, so it is rejected here
    instead of being dropped without a trace.
    """
    for _ in range(MAX_REF_CHAIN):
        if isinstance(node, dict) and isinstance(node.get("$ref"), str):
            extra = sorted(set(node) - {"$ref"} - REFERENCE_SIBLINGS)
            if extra:
                raise OpenAPIResolutionError(
                    f"$ref {node['$ref']!r} has sibling keys {extra}; a 3.1 Reference "
                    "Object may carry only summary and description"
                )
            node = _resolve_ref(document, node["$ref"])
        else:
            return node
    raise OpenAPIResolutionError("$ref chain is too deep or cyclic")


def _is_geojson_type(document: dict[str, Any], node: Any, depth: int = 0) -> bool:
    """True when a schema node is, or can only be, a GeoJSON geometry type.

    The const and enum next to a $ref are checked before the ref is followed.
    """
    if depth > MAX_REF_CHAIN:
        raise OpenAPIResolutionError("schema nesting too deep while checking GeoJSON type")
    if not isinstance(node, dict):
        return False
    values: list[Any] = []
    if "const" in node:
        values.append(node["const"])
    if isinstance(node.get("enum"), list):
        values.extend(node["enum"])
    if any(isinstance(value, str) and value in GEOJSON_TYPES for value in values):
        return True
    if isinstance(node.get("$ref"), str):
        target = _resolve_ref(document, node["$ref"])
        if _is_geojson_type(document, target, depth + 1):
            return True
    for key in ("allOf", "anyOf", "oneOf"):
        for option in node.get(key) or []:
            if _is_geojson_type(document, option, depth + 1):
                return True
    return False


def _is_geojson_object(value: Any) -> bool:
    """True for an object that is itself a GeoJSON geometry, such as a const or enum payload."""
    return isinstance(value, dict) and value.get("type") in GEOJSON_TYPES


def _scan_schema(
    document: dict[str, Any],
    node: Any,
    component: str,
    pointer: str,
    occurrence: str,
    ancestors: frozenset[int],
    follow: bool,
    hits: set[tuple[str, str, str]],
    pending: list[tuple[str, str, frozenset[int]]],
) -> None:
    """Record geometry hits in one schema. Queue every $ref it reaches.

    `pointer` is the JSON pointer inside `component`, and `occurrence` is the
    response location where this component was entered. The location of a $ref
    use is `occurrence + pointer`, so a use at a new pointer inside a referenced
    component is a new location, even when the component itself is reached the
    same way. `ancestors` holds the ids of the ref targets on the current walk
    path. `follow` is False when the walk closes a cycle: the component's own
    hits are recorded at the new location, but its refs are not queued again.
    Sibling keys of a $ref are scanned too, so a property next to a $ref is never
    skipped.
    """
    if isinstance(node, dict):
        # An object-valued const or enum can carry a whole GeoJSON geometry. The name checks
        # below read only properties, so check these payloads directly.
        if _is_geojson_object(node.get("const")):
            hits.add((occurrence, component, f"{pointer}/const"))
        if isinstance(node.get("enum"), list):
            for index, value in enumerate(node["enum"]):
                if _is_geojson_object(value):
                    hits.add((occurrence, component, f"{pointer}/enum/{index}"))
        if "patternProperties" in node:
            raise OpenAPIResolutionError(
                f"patternProperties at {occurrence}{pointer} is not supported: the name-based "
                "guard cannot see a pattern key, so the schema must be reviewed by hand"
            )
        ref = node.get("$ref")
        if isinstance(ref, str):
            if follow:
                pending.append((ref, occurrence + pointer, ancestors))
            node = {key: value for key, value in node.items() if key != "$ref"}
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                for name, sub in value.items():
                    if name in GEOMETRY_PROPERTY_NAMES:
                        hits.add((occurrence, component, f"{pointer}/properties/{_escape(name)}"))
                if _is_geojson_type(document, value.get("type")):
                    hits.add((occurrence, component, f"{pointer}/properties/type"))
                for name, sub in value.items():
                    _scan_schema(
                        document,
                        sub,
                        component,
                        f"{pointer}/properties/{_escape(name)}",
                        occurrence,
                        ancestors,
                        follow,
                        hits,
                        pending,
                    )
            else:
                _scan_schema(
                    document,
                    value,
                    component,
                    f"{pointer}/{_escape(key)}",
                    occurrence,
                    ancestors,
                    follow,
                    hits,
                    pending,
                )
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _scan_schema(
                document,
                value,
                component,
                f"{pointer}/{index}",
                occurrence,
                ancestors,
                follow,
                hits,
                pending,
            )


def _reachable_pairs(document: dict[str, Any], ref: str) -> set[tuple[str, str]]:
    """Return every (component, pointer) geometry hit reachable from a $ref target.

    This walk is cycle-safe on its own: each ref string is expanded once. It is
    the full expanded subtree, so a hit behind a chain of refs is included.
    """
    pairs: set[tuple[str, str]] = set()
    seen: set[str] = set()
    queue = [ref]
    while queue:
        current = queue.pop()
        if current in seen:
            continue
        seen.add(current)
        target = _resolve_ref(document, current)
        hits: set[tuple[str, str, str]] = set()
        pending: list[tuple[str, str, frozenset[int]]] = []
        _scan_schema(document, target, current, "", "<reachable>", frozenset(), True, hits, pending)
        pairs.update((component, pointer) for _, component, pointer in hits)
        queue.extend(queued_ref for queued_ref, _, _ in pending)
    return pairs


def _drain_refs(
    document: dict[str, Any],
    pending: list[tuple[str, str, frozenset[int]]],
    hits: set[tuple[str, str, str]],
) -> None:
    """Follow every queued $ref. A ref already on its own walk path closes a cycle.

    A cycle is cut after one expansion, so the walk stays finite. The cut is safe
    only when every geometry hit reachable through the cut target is already
    recorded at the cut site. Otherwise the cut hides a use, and the guard raises.
    """
    while pending:
        ref, site, ancestors = pending.pop()
        target = _resolve_ref(document, ref)
        if id(target) in ancestors:
            direct: set[tuple[str, str, str]] = set()
            _scan_schema(document, target, ref, "", site, ancestors, False, direct, [])
            direct_pairs = {(component, pointer) for _, component, pointer in direct}
            hidden = _reachable_pairs(document, ref) - direct_pairs
            if hidden:
                raise OpenAPIResolutionError(
                    f"$ref cycle at {site} closes on {ref!r}, and the cycle hides geometry "
                    f"that the cut does not report: {sorted(hidden)}. The guard cannot key "
                    "recursive locations, so the schema needs a manual review"
                )
            hits.update(direct)
        else:
            _scan_schema(
                document,
                target,
                ref,
                "",
                site,
                ancestors | {id(target)},
                True,
                hits,
                pending,
            )


def _operations(
    document: dict[str, Any], raw_item: Any, depth: int = 0
) -> list[tuple[str, dict[str, Any]]]:
    """Return every (method, operation) of a path item, including a $ref'd item.

    A path item that is a $ref can also carry local operations. Both are returned.
    """
    if not isinstance(raw_item, dict):
        return []
    if depth > MAX_REF_CHAIN:
        raise OpenAPIResolutionError("path item $ref chain is too deep or cyclic")
    operations = [
        (method, operation)
        for method, operation in raw_item.items()
        if method in HTTP_METHODS and isinstance(operation, dict)
    ]
    if isinstance(raw_item.get("$ref"), str):
        target = _resolve_ref(document, raw_item["$ref"])
        operations.extend(_operations(document, target, depth + 1))
    return operations


def _declares_success_schema(operation: dict[str, Any]) -> bool:
    """True when at least one 2xx response in the export carries a content schema."""
    for status, raw_response in (operation.get("responses") or {}).items():
        if not str(status).startswith("2") or not isinstance(raw_response, dict):
            continue
        media_types = (raw_response.get("content") or {}).values()
        if any(isinstance(media, dict) and "schema" in media for media in media_types):
            return True
    return False


def find_geometry_exposures(document: dict[str, Any]) -> set[Exposure]:
    """Return every (method, path, status, occurrence, component, pointer) with geometry."""
    exposures: set[Exposure] = set()
    for path, raw_item in (document.get("paths") or {}).items():
        for method, operation in _operations(document, raw_item):
            for status, raw_response in (operation.get("responses") or {}).items():
                response = _deref(document, raw_response)
                if not isinstance(response, dict):
                    continue
                hits: set[tuple[str, str, str]] = set()
                pending: list[tuple[str, str, frozenset[int]]] = []
                for media_type, media in (response.get("content") or {}).items():
                    if isinstance(media, dict) and "schema" in media:
                        root = f"/content/{_escape(media_type)}/schema"
                        _scan_schema(
                            document,
                            media["schema"],
                            INLINE,
                            "",
                            root,
                            frozenset(),
                            True,
                            hits,
                            pending,
                        )
                for name, raw_header in (response.get("headers") or {}).items():
                    header = _deref(document, raw_header)
                    if not isinstance(header, dict):
                        continue
                    header_locations = []
                    if "schema" in header:
                        header_locations.append(
                            (header["schema"], f"/headers/{_escape(name)}/schema")
                        )
                    for media_type, media in (header.get("content") or {}).items():
                        if isinstance(media, dict) and "schema" in media:
                            location = (
                                f"/headers/{_escape(name)}/content/{_escape(media_type)}/schema"
                            )
                            header_locations.append((media["schema"], location))
                    for schema, location in header_locations:
                        _scan_schema(
                            document,
                            schema,
                            INLINE,
                            "",
                            location,
                            frozenset(),
                            True,
                            hits,
                            pending,
                        )
                _drain_refs(document, pending, hits)
                for occurrence, component, pointer in hits:
                    exposures.add((method, path, status, occurrence, component, pointer))
    return exposures


def compare_exposures(document: dict[str, Any]) -> tuple[set[Exposure], set[Exposure]]:
    """Return (unexpected, stale) exposures compared with the known list."""
    found = find_geometry_exposures(document)
    return found - KNOWN_GEOMETRY_EXPOSURES, KNOWN_GEOMETRY_EXPOSURES - found


def _overlaps_public_prefix(path: str) -> bool:
    """True when a mount at ``path`` could contain a route under ``PUBLIC_PREFIX``.

    Conservative on purpose. The root, a first segment named ``public``, and a first segment
    that is a path parameter such as ``{version}`` can all match ``/public/v1/...``, so each
    counts as overlapping. A literal comparison would miss a parameterized mount.
    """
    segments = [segment for segment in path.split("/") if segment]
    if not segments:
        return True
    first = segments[0]
    return first == PUBLIC_PREFIX.strip("/").split("/")[0] or "{" in first


def _route_may_serve_public(path: str) -> bool:
    """True when a route at ``path`` could match a request under ``PUBLIC_PREFIX``.

    Only a route whose first segment is a path parameter or the literal ``public`` can match
    there. A root route ``/`` or a plain ``/v1`` route cannot, so it is not flagged.
    """
    segments = [segment for segment in path.split("/") if segment]
    if not segments:
        return False
    first = segments[0]
    return first == PUBLIC_PREFIX.strip("/").split("/")[0] or "{" in first


def enumerate_public_routes(app: Any) -> list[tuple[str, str, Any]]:
    """Return (method, path, route) for every route under /public/v1 in the app.

    A route that is not an APIRoute has no method list here, so it is returned
    with the method "<non-APIRoute>" and a route of None.
    """
    from fastapi.routing import APIRoute

    routes: list[tuple[str, str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for route in app.routes:
        path = getattr(route, "path", "")
        if not isinstance(route, APIRoute) and _overlaps_public_prefix(path):
            # A mounted sub-application keeps its routes out of this list, so a mount that
            # covers /public/v1 could hide a geometry-returning route. Fail closed.
            raise OpenAPIResolutionError(
                f"mount at {path!r} overlaps {PUBLIC_PREFIX!r}; its routes cannot be enumerated"
            )
        if not path.startswith(PUBLIC_PREFIX):
            if _route_may_serve_public(path):
                # A route whose literal path is outside /public/v1 can still answer there, for
                # example /{version}/v1/boundaries. Its schema cannot be checked, so fail closed.
                raise OpenAPIResolutionError(
                    f"route {path!r} may serve {PUBLIC_PREFIX!r}; its path is not literal"
                )
            continue
        if not isinstance(route, APIRoute):
            routes.append(("<non-APIRoute>", path, None))
            continue
        for method in route.methods:
            key = (method.upper(), path)
            if key in seen:
                # FastAPI dispatches to the first registration, but the export describes the
                # last. Two registrations of one operation can hide a geometry-returning one.
                raise OpenAPIResolutionError(f"duplicate public registration {key!r}")
            seen.add(key)
            routes.append((key[0], path, route))
    return routes


def find_undocumented_public_routes(app: Any, document: dict[str, Any]) -> set[tuple[str, str]]:
    """Return (method, path) pairs under /public/v1 whose response is not declared.

    A pair is reported when the app does not list the route in the export, when
    the route has no response model, or when its documented 2xx response has no
    content schema. A route that returns a raw Response without a model is caught
    here, because the export then has no schema for it to scan.
    """
    documented = document.get("paths") or {}
    missing: set[tuple[str, str]] = set()
    for method, path, route in enumerate_public_routes(app):
        if route is None:
            missing.add((method, path))
            continue
        operation = (documented.get(path) or {}).get(method.lower())
        if (
            not route.include_in_schema
            or operation is None
            or route.response_model is None
            or not _declares_success_schema(operation)
        ):
            missing.add((method, path))
    return missing


# Known exposures already served on main, one entry per (method, path, status,
# occurrence, component, pointer). None is approved for new use. BBA1-5274 does not
# remove them. The occurrence is the true response location of the $ref use. Seven
# entries were re-keyed from the response root to the list item (OCC_ITEM) or to
# the matching_locations item under it. The same eight exposures are found; the old
# root key came from the collapse that the BBA1-5274 review found (F1).
KNOWN_GEOMETRY_EXPOSURES: frozenset[Exposure] = frozenset(
    {
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/locations/",
            "200",
            "/content/application~1json/schema/properties/items/items",
            "#/components/schemas/PublicLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/locations/geo-search",
            "200",
            "/content/application~1json/schema/properties/items/items",
            "#/components/schemas/PublicLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/locations/search",
            "200",
            "/content/application~1json/schema/properties/items/items",
            "#/components/schemas/PublicLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/locations/{location_id}",
            "200",
            "/content/application~1json/schema",
            "#/components/schemas/PublicLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/articles/{article_id}/locations",
            "200",
            "/content/application~1json/schema/properties/items/items",
            "#/components/schemas/PublicArticleLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/articles/geo-search",
            "200",
            "/content/application~1json/schema/properties/items/items/properties/matching_locations/items",
            "#/components/schemas/PublicArticleLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "get",
            "/public/v1/projects/{project_slug}/articles/geo-cells/{h3_cell}",
            "200",
            "/content/application~1json/schema/properties/items/items/properties/matching_locations/items",
            "#/components/schemas/PublicArticleLocationOut",
            "/properties/geometry_json",
        ),
        # Known exposure, not approved for new use. BBA1-5274 does not remove it.
        (
            "post",
            "/public/v1/projects/{project_slug}/articles/geo-cells/query",
            "200",
            "/content/application~1json/schema/properties/items/items/properties/matching_locations/items",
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
    """The check must enumerate real routes; an empty enumeration is a failure."""
    from core_api.main import app as core_app

    enumerated = {(method, path) for method, path, _ in enumerate_public_routes(core_app)}
    assert len(enumerated) > 0, "no /public/v1 routes enumerated from the app"
    known_route = ("GET", f"{PUBLIC_PREFIX}/projects/{{project_slug}}/locations/search")
    assert known_route in enumerated, sorted(enumerated)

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
            OCC_ROOT,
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
            OCC_ROOT,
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
    assert {key[1] for key in found} == {"/public/v1/const", "/public/v1/ref"}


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
        ("get", "/public/v1/r", "200", OCC_ROOT, INLINE, "/properties/geometry")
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
        OCC_ROOT,
        "#/components/schemas/BoundaryOut",
        "/properties/coordinates",
    ) in found
    assert (
        "get",
        "/public/v1/target",
        "200",
        OCC_ROOT,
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
            OCC_ROOT,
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
        key[4:] == ("#/components/schemas/PublicLocationOut", "/properties/geometry")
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
            OCC_ITEM,
            "#/components/schemas/PublicLocationOut",
            "/properties/geometry_json",
        )
    }


def _hit_pairs(found: set[Any]) -> set[tuple[str, str]]:
    """(component, pointer) of each exposure; works for any exposure key shape."""
    return {(key[-2], key[-1]) for key in found}


def test_second_use_of_allowed_component_is_new_exposure() -> None:
    """F2: a second property that references PublicLocationOut is a new exposure."""
    doc = export_public_openapi.export_public_openapi()
    route = "/public/v1/projects/{project_slug}/locations/"
    media = doc["paths"][route]["get"]["responses"]["200"]["content"]["application/json"]
    media["schema"] = {
        "type": "object",
        "properties": {
            "page": media["schema"],
            "extra": {"$ref": "#/components/schemas/PublicLocationOut"},
        },
    }
    unexpected, _ = compare_exposures(doc)
    assert any("/properties/extra" in repr(key) for key in unexpected), sorted(unexpected)


def test_geometry_next_to_ref_is_scanned() -> None:
    """F1: properties that sit beside a $ref are scanned, not dropped."""
    document = _document(
        {
            "/public/v1/sibling": {
                "get": {
                    "responses": {
                        "200": _json_response(
                            {
                                "$ref": "#/components/schemas/Base",
                                "properties": {"geometry_json": {"type": "object"}},
                            }
                        )
                    }
                }
            }
        },
        {"Base": {"type": "object", "properties": {"name": {"type": "string"}}}},
    )

    assert _hit_pairs(find_geometry_exposures(document)) == {(INLINE, "/properties/geometry_json")}


def test_route_with_undeclared_response_is_reported() -> None:
    """F3: a route that returns a raw JSONResponse, with no response model, is reported."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    app = FastAPI()

    @app.get("/public/v1/raw", response_class=JSONResponse, response_model=None)
    def raw():  # type: ignore[no-untyped-def]
        return JSONResponse({"ok": True})

    assert find_undocumented_public_routes(app, app.openapi()) == {("GET", "/public/v1/raw")}


def test_scalar_ref_target_fails_loudly() -> None:
    """F7: a $ref that points at a scalar is an unsupported form and must raise."""
    import pytest

    document = _document(
        {
            "/public/v1/scalar": {
                "get": {
                    "responses": {
                        "200": _json_response({"$ref": "#/components/schemas/Shape/type"})
                    }
                }
            }
        },
        {"Shape": {"type": "object"}},
    )

    with pytest.raises(OpenAPIResolutionError):
        find_geometry_exposures(document)


def test_percent_encoded_ref_resolves() -> None:
    """F7: a percent-encoded JSON pointer in a $ref resolves to its component."""
    ref = "#/components/schemas/Shape%20Out"
    document = _document(
        {"/public/v1/pct": {"get": {"responses": {"200": _json_response({"$ref": ref})}}}},
        {"Shape Out": {"type": "object", "properties": {"geometry": {"type": "object"}}}},
    )

    assert _hit_pairs(find_geometry_exposures(document)) == {(ref, "/properties/geometry")}


def test_pattern_properties_fails_loudly() -> None:
    """F5: a patternProperties schema makes the guard fail, never pass silently.

    A name-based check cannot see a geometry name that appears only as a pattern
    key. So the guard refuses the schema, and a reviewer must look at it by hand.
    """
    import pytest

    document = _document(
        {
            "/public/v1/pattern": {
                "get": {
                    "responses": {
                        "200": _json_response(
                            {
                                "type": "object",
                                "patternProperties": {"^geometry": {"type": "object"}},
                            }
                        )
                    }
                }
            }
        },
    )

    with pytest.raises(OpenAPIResolutionError, match="patternProperties"):
        find_geometry_exposures(document)


def _walk_keys(node: Any, key: str, where: str = "") -> list[str]:
    """Return the JSON-ish location of every dict member named key."""
    found: list[str] = []
    if isinstance(node, dict):
        if key in node:
            found.append(where or "/")
        for name, value in node.items():
            found.extend(_walk_keys(value, key, f"{where}/{name}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(_walk_keys(value, key, f"{where}/{index}"))
    return found


def test_export_has_no_pattern_properties() -> None:
    """F5 pin on the real document: the export has no patternProperties anywhere.

    The guard fails on patternProperties, so this test is the check that the real
    export never needs that path. If the export adds one, this test fails and the
    schema needs a manual review.
    """
    document = export_public_openapi.export_public_openapi()
    assert _walk_keys(document, "patternProperties") == []


def _links_or_callbacks_violations(document: dict[str, Any]) -> list[str]:
    """List every operation callbacks or response links, after following $ref.

    Path items and responses are dereferenced first, so a $ref'd path item or
    response cannot hide its callbacks or links from this check.
    """
    violations: list[str] = []
    for path, raw_item in (document.get("paths") or {}).items():
        for method, operation in _operations(document, raw_item):
            if "callbacks" in operation:
                violations.append(f"{method} {path} has callbacks")
            for status, raw_response in (operation.get("responses") or {}).items():
                response = _deref(document, raw_response)
                if isinstance(response, dict) and "links" in response:
                    violations.append(f"{method} {path} {status} has links")
    return violations


def test_export_has_no_links_or_callbacks() -> None:
    """F4 pin: the guard does not visit OpenAPI links or callbacks, because the export has none.

    Only operation and response objects are checked. A schema property named
    "links" is not an OpenAPI link object. If the export starts to emit links or
    callbacks, the docstring claim no longer holds. Extend the guard, then change this test.
    """
    document = export_public_openapi.export_public_openapi()
    assert _links_or_callbacks_violations(document) == []


def test_links_and_callbacks_behind_refs_are_reported() -> None:
    """The invariant sees links and callbacks behind a $ref'd path item or response."""
    document = _document(
        {
            "/public/v1/by-ref-item": {"$ref": "#/paths/~1public~1v1~1target"},
            "/public/v1/target": {
                "get": {
                    "callbacks": {"onEvent": {}},
                    "responses": {"200": {"$ref": "#/components/responses/WithLinks"}},
                }
            },
        },
        responses={"WithLinks": {"description": "ok", "links": {"next": {}}}},
    )

    # The target is itself a path item, so it is reported as well as the $ref alias.
    assert sorted(_links_or_callbacks_violations(document)) == sorted(
        [
            "get /public/v1/by-ref-item has callbacks",
            "get /public/v1/by-ref-item 200 has links",
            "get /public/v1/target has callbacks",
            "get /public/v1/target 200 has links",
        ]
    )


def test_second_use_inside_referenced_component_is_new_exposure() -> None:
    """HIGH regression (review F1): a second use of an allowlisted geometry component
    inside a referenced component is a new exposure, not an inherited occurrence.

    PaginatedResponse is a referenced component on the locations route. Adding a
    second reference to PublicLocationOut inside it, at a new pointer, must be
    reported. The old walk gave every ref inside a referenced component the entry
    occurrence, so this use collapsed into the known key and passed.
    """
    doc = export_public_openapi.export_public_openapi()
    route = "/public/v1/projects/{project_slug}/locations/"
    schemas = doc["components"]["schemas"]
    wrapper = schemas["PaginatedResponse_PublicLocationOut_"]
    wrapper["properties"]["extra"] = {"$ref": "#/components/schemas/PublicLocationOut"}

    unexpected, stale = compare_exposures(doc)
    assert stale == set()
    assert (
        "get",
        route,
        "200",
        OCC_ROOT + "/properties/extra",
        "#/components/schemas/PublicLocationOut",
        "/properties/geometry_json",
    ) in unexpected, sorted(unexpected)


def test_second_use_in_synthetic_referenced_component_is_new_exposure() -> None:
    """HIGH regression, synthetic form: two uses inside one referenced component.

    Holder references Geo at /properties/a and /properties/b. Both are real uses.
    The old walk keyed both at the root, so one exposure key covered two locations.
    """
    document = _document(
        {
            "/public/v1/two": {
                "get": {
                    "responses": {"200": _json_response({"$ref": "#/components/schemas/Holder"})}
                }
            }
        },
        {
            "Holder": {
                "type": "object",
                "properties": {
                    "a": {"$ref": "#/components/schemas/Geo"},
                    "b": {"$ref": "#/components/schemas/Geo"},
                },
            },
            "Geo": {"type": "object", "properties": {"geometry_json": {"type": "object"}}},
        },
    )

    assert find_geometry_exposures(document) == {
        (
            "get",
            "/public/v1/two",
            "200",
            OCC_ROOT + "/properties/a",
            "#/components/schemas/Geo",
            "/properties/geometry_json",
        ),
        (
            "get",
            "/public/v1/two",
            "200",
            OCC_ROOT + "/properties/b",
            "#/components/schemas/Geo",
            "/properties/geometry_json",
        ),
    }


def test_self_reference_of_allowed_component_is_new_exposure() -> None:
    """HIGH review example: PublicLocationOut gets an extra ref to itself.

    The self-reference is a new use at /properties/extra, so it is reported. The
    walk closes the cycle without looping forever.
    """
    doc = export_public_openapi.export_public_openapi()
    route = "/public/v1/projects/{project_slug}/locations/"
    doc["components"]["schemas"]["PublicLocationOut"]["properties"]["extra"] = {
        "$ref": "#/components/schemas/PublicLocationOut"
    }

    unexpected, _ = compare_exposures(doc)
    assert (
        "get",
        route,
        "200",
        OCC_ITEM + "/properties/extra",
        "#/components/schemas/PublicLocationOut",
        "/properties/geometry_json",
    ) in unexpected, sorted(unexpected)


def test_cycle_between_components_terminates_and_reports_each_use() -> None:
    """Ancestry cycle detection: A -> B -> A closes, and A's hit is seen at both uses."""
    document = _document(
        {
            "/public/v1/cycle": {
                "get": {"responses": {"200": _json_response({"$ref": "#/components/schemas/A"})}}
            }
        },
        {
            "A": {
                "type": "object",
                "properties": {
                    "geometry": {"type": "object"},
                    "next": {"$ref": "#/components/schemas/B"},
                },
            },
            "B": {
                "type": "object",
                "properties": {"back": {"$ref": "#/components/schemas/A"}},
            },
        },
    )

    found = find_geometry_exposures(document)
    occurrences = {key[3] for key in found if key[4] == "#/components/schemas/A"}
    assert occurrences == {OCC_ROOT, OCC_ROOT + "/properties/next/properties/back"}


def test_path_item_ref_keeps_local_operations() -> None:
    """MEDIUM: a path item with $ref and a local operation scans both."""
    document = _document(
        {
            "/public/v1/mixed": {
                "$ref": "#/paths/~1public~1v1~1mixed-target",
                "post": {
                    "responses": {
                        "200": _json_response(
                            {"type": "object", "properties": {"geometry": {"type": "object"}}}
                        )
                    }
                },
            },
            "/public/v1/mixed-target": {
                "get": {"responses": {"200": _json_response({"type": "object"})}}
            },
        },
    )

    assert find_geometry_exposures(document) == {
        ("post", "/public/v1/mixed", "200", OCC_ROOT, INLINE, "/properties/geometry")
    }


def test_geojson_const_or_enum_next_to_ref_is_flagged() -> None:
    """MEDIUM: a $ref'd type with a sibling const or enum is still a GeoJSON type."""
    document = _document(
        {
            "/public/v1/c": {
                "get": {
                    "responses": {
                        "200": _json_response(
                            {
                                "type": "object",
                                "properties": {
                                    "type": {"$ref": "#/components/schemas/Str", "const": "Polygon"}
                                },
                            }
                        )
                    }
                }
            },
            "/public/v1/e": {
                "get": {
                    "responses": {
                        "200": _json_response(
                            {
                                "type": "object",
                                "properties": {
                                    "type": {
                                        "$ref": "#/components/schemas/Str",
                                        "enum": ["MultiPoint"],
                                    }
                                },
                            }
                        )
                    }
                }
            },
        },
        {"Str": {"type": "string"}},
    )

    found = find_geometry_exposures(document)
    assert {(key[1], key[5]) for key in found} == {
        ("/public/v1/c", "/properties/type"),
        ("/public/v1/e", "/properties/type"),
    }


def test_options_route_with_geometry_is_scanned_and_checked() -> None:
    """MEDIUM: an OPTIONS route that returns geometry is scanned and must be documented."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel

    class Shape(BaseModel):
        geometry: dict[str, Any]

    app = FastAPI()

    @app.options("/public/v1/opt", response_model=Shape)
    def opt() -> Shape:
        return Shape(geometry={})

    @app.api_route("/public/v1/opt-raw", methods=["OPTIONS"], response_class=JSONResponse)
    def opt_raw():  # type: ignore[no-untyped-def]
        return JSONResponse({"ok": True})

    doc = app.openapi()
    found = find_geometry_exposures(doc)
    assert (
        "options",
        "/public/v1/opt",
        "200",
        OCC_ROOT,
        "#/components/schemas/Shape",
        "/properties/geometry",
    ) in found
    assert find_undocumented_public_routes(app, doc) == {("OPTIONS", "/public/v1/opt-raw")}


def test_percent_encoded_slash_is_a_pointer_separator() -> None:
    """LOW: RFC 6901 section 6 decodes the fragment first, so %2F separates tokens."""
    ref = "#/components%2Fschemas%2FShape"
    document = _document(
        {"/public/v1/slash": {"get": {"responses": {"200": _json_response({"$ref": ref})}}}},
        {"Shape": {"type": "object", "properties": {"geometry": {"type": "object"}}}},
    )

    assert _hit_pairs(find_geometry_exposures(document)) == {(ref, "/properties/geometry")}


def test_percent_decoding_precedes_tilde_unescape() -> None:
    """LOW: %7E1 decodes to ~1 first, then ~1 unescapes to /, so the key a/b resolves."""
    ref = "#/components/schemas/a%7E1b"
    document = _document(
        {"/public/v1/tilde": {"get": {"responses": {"200": _json_response({"$ref": ref})}}}},
        {"a/b": {"type": "object", "properties": {"geometry": {"type": "object"}}}},
    )

    assert _hit_pairs(find_geometry_exposures(document)) == {(ref, "/properties/geometry")}


def test_recursive_wrapper_mutation_on_real_export_fails_closed() -> None:
    """HIGH review item: a self-ref on the locations wrapper must not pass silently.

    PaginatedResponse_PublicLocationOut_ gets properties.extra, a $ref back to itself.
    Its items[] reaches PublicLocationOut. The walk closes the cycle on the wrapper,
    and the cut hides a use that the old code dropped without a report. The guard
    must raise instead.
    """
    import pytest

    wrapper = "PaginatedResponse_PublicLocationOut_"
    doc = export_public_openapi.export_public_openapi()
    doc["components"]["schemas"][wrapper]["properties"]["extra"] = {
        "$ref": f"#/components/schemas/{wrapper}"
    }

    with pytest.raises(OpenAPIResolutionError, match=wrapper):
        find_geometry_exposures(doc)


def test_synthetic_recursive_wrapper_without_geometry_terminates() -> None:
    """Control: a recursive wrapper with no geometry anywhere terminates and passes."""
    document = _document(
        {
            "/public/v1/tree": {
                "get": {"responses": {"200": _json_response({"$ref": "#/components/schemas/Wrap"})}}
            }
        },
        {
            "Wrap": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "extra": {"$ref": "#/components/schemas/Wrap"},
                    "items": {
                        "type": "array",
                        "items": {"$ref": "#/components/schemas/Plain"},
                    },
                },
            },
            "Plain": {"type": "object", "properties": {"label": {"type": "string"}}},
        },
    )

    assert find_geometry_exposures(document) == set()


def test_synthetic_recursive_wrapper_hiding_geometry_fails_closed() -> None:
    """Synthetic form of the HIGH item: a cycle on a wrapper hides a geometry use."""
    import pytest

    document = _document(
        {
            "/public/v1/tree": {
                "get": {"responses": {"200": _json_response({"$ref": "#/components/schemas/Wrap"})}}
            }
        },
        {
            "Wrap": {
                "type": "object",
                "properties": {
                    "extra": {"$ref": "#/components/schemas/Wrap"},
                    "items": {
                        "type": "array",
                        "items": {"$ref": "#/components/schemas/Geo"},
                    },
                },
            },
            "Geo": {"type": "object", "properties": {"geometry_json": {"type": "object"}}},
        },
    )

    with pytest.raises(OpenAPIResolutionError, match="#/components/schemas/Wrap"):
        find_geometry_exposures(document)


def test_header_schema_geometry_is_reported() -> None:
    """MEDIUM review item: a header schema with geometry_json is reported at its location."""
    header_schema = {"type": "object", "properties": {"geometry_json": {"type": "object"}}}
    response = {
        "description": "ok",
        "headers": {
            "X-Shape": {"schema": header_schema},
            "X-Shape-Json": {"content": {"application/json": {"schema": header_schema}}},
        },
    }
    document = _document({"/public/v1/h": {"get": {"responses": {"200": response}}}})

    assert find_geometry_exposures(document) == {
        (
            "get",
            "/public/v1/h",
            "200",
            "/headers/X-Shape/schema",
            INLINE,
            "/properties/geometry_json",
        ),
        (
            "get",
            "/public/v1/h",
            "200",
            "/headers/X-Shape-Json/content/application~1json/schema",
            INLINE,
            "/properties/geometry_json",
        ),
    }


def test_response_ref_with_sibling_content_fails_loudly() -> None:
    """LOW review item: a response $ref with a sibling content key is rejected, not dropped."""
    import pytest

    boundary = {
        "description": "ok",
        "content": {"application/json": {"schema": {"type": "object"}}},
    }
    bad = _document(
        {
            "/public/v1/sib": {
                "get": {
                    "responses": {
                        "200": {
                            "$ref": "#/components/responses/Boundary",
                            "content": {"application/json": {"schema": {"type": "object"}}},
                        }
                    }
                }
            }
        },
        responses={"Boundary": boundary},
    )
    with pytest.raises(OpenAPIResolutionError, match="sibling keys"):
        find_geometry_exposures(bad)

    allowed = _document(
        {
            "/public/v1/sib": {
                "get": {
                    "responses": {
                        "200": {
                            "$ref": "#/components/responses/Boundary",
                            "description": "same response",
                        }
                    }
                }
            }
        },
        responses={"Boundary": boundary},
    )
    assert find_geometry_exposures(allowed) == set()


def test_mount_that_covers_the_public_prefix_fails_closed() -> None:
    """A sub-application mounted at /public could hold /public/v1 routes the list does not show."""
    from fastapi import FastAPI

    app = FastAPI()
    sub = FastAPI()

    @sub.get("/v1/boundaries")
    def boundaries() -> dict[str, Any]:
        return {"geometry_json": {}}

    app.mount("/public", sub)
    with pytest.raises(OpenAPIResolutionError, match="overlaps"):
        enumerate_public_routes(app)


def test_mount_outside_the_public_prefix_is_not_an_error() -> None:
    from fastapi import FastAPI

    app = FastAPI()
    app.mount("/static", FastAPI())
    assert enumerate_public_routes(app) == []


def test_parameterized_mount_over_the_public_prefix_fails_closed() -> None:
    """A mount at /public/{version} serves /public/v1/... but a literal check does not see it."""
    from fastapi import FastAPI

    app = FastAPI()
    sub = FastAPI()

    @sub.get("/boundaries")
    def boundaries() -> dict[str, Any]:
        return {"geometry_json": {}}

    app.mount("/public/{version}", sub)
    with pytest.raises(OpenAPIResolutionError, match="overlaps"):
        enumerate_public_routes(app)


def test_root_mount_fails_closed() -> None:
    from fastapi import FastAPI

    app = FastAPI()
    app.mount("", FastAPI())
    with pytest.raises(OpenAPIResolutionError, match="overlaps"):
        enumerate_public_routes(app)


def test_parameterized_api_route_over_the_public_prefix_fails_closed() -> None:
    """A route at /{version}/v1/boundaries answers /public/v1/boundaries when version=public."""
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/{version}/v1/boundaries", include_in_schema=False)
    def boundaries(version: str) -> dict[str, Any]:
        return {"geometry_json": {}}

    with pytest.raises(OpenAPIResolutionError, match="may serve"):
        enumerate_public_routes(app)


def test_ordinary_root_and_v1_routes_are_not_flagged() -> None:
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/")
    def root() -> dict[str, Any]:
        return {}

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {}

    assert enumerate_public_routes(app) == []


def test_duplicate_public_registration_fails_closed() -> None:
    """The first registration answers requests, but the export describes the last one."""
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/public/v1/example")
    def first() -> dict[str, Any]:
        return {"geometry_json": {}}

    @app.get("/public/v1/example")
    def second() -> dict[str, Any]:
        return {}

    with pytest.raises(OpenAPIResolutionError, match="duplicate"):
        enumerate_public_routes(app)


def test_object_valued_const_and_enum_geometry_is_reported() -> None:
    """Known-bad case: a GeoJSON geometry as an object const or enum entry is not a property."""
    polygon = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
    document = _document(
        {
            "/public/v1/const": {
                "get": {"responses": {"200": _json_response({"$ref": "#/components/schemas/C"})}}
            },
            "/public/v1/enum": {
                "get": {"responses": {"200": _json_response({"$ref": "#/components/schemas/E"})}}
            },
        },
        {
            "C": {"type": "object", "properties": {"shape": {"const": polygon}}},
            "E": {"type": "object", "properties": {"shape": {"enum": [polygon]}}},
        },
    )
    found = find_geometry_exposures(document)
    assert {key[1] for key in found} == {"/public/v1/const", "/public/v1/enum"}
