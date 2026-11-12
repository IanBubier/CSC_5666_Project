"""Compare release metadata without pooling records or asserting equivalence."""

from survey_ml.harmonization.metadata import HarmonizationError


def compare_schemas(left, right, mappings=None):
    if left["source"] != right["source"]:
        raise HarmonizationError("Cross-source schema pooling is not supported; surveys remain independent")
    mappings = mappings or []
    explicit = {}
    used_right = set()
    for item in mappings:
        if not item.get("justification") or item.get("left") not in left["variables"] or item.get("right") not in right["variables"]:
            raise HarmonizationError("Schema mappings require existing variables and a justification")
        if item["left"] in explicit or item["right"] in used_right:
            raise HarmonizationError("Schema mappings must be one-to-one")
        explicit[item["left"]] = item
        used_right.add(item["right"])
    comparisons = []
    for name, first in left["variables"].items():
        mapped = explicit.get(name)
        other = mapped["right"] if mapped else name
        if other not in right["variables"]:
            continue
        second = right["variables"][other]
        fields = ("label", "description", "semantic_type", "units", "value_labels", "missing_codes",
                  "response_ranges", "eligibility", "universe_expression", "category_order", "notes")
        differences = [field for field in fields if first.get(field) != second.get(field)]
        comparisons.append({"left": name, "right": other, "differences": differences,
                            "mapping_justification": mapped["justification"] if mapped else None,
                            "status": "incompatible_or_review_required" if differences else "metadata_equal_requires_review",
                            "safe_to_pool": False})
    return {"source": left["source"], "left_release": left["release"], "right_release": right["release"],
            "comparisons": comparisons, "left_only": sorted(set(left["variables"]) - {r["left"] for r in comparisons}),
            "right_only": sorted(set(right["variables"]) - {r["right"] for r in comparisons}),
            "pooling_performed": False, "release_identity_required": True}
