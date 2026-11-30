from copy import deepcopy
import json
from pathlib import Path

import pandas as pd
import pytest

from survey_ml.config import ConfigurationError
from survey_ml.harmonization.dictionary import build_dictionary
from survey_ml.harmonization.documentation import parse_nhanes_html, parse_nhis_sas, parse_nhis_page, parse_pdf_response_table
from survey_ml.harmonization.metadata import HarmonizationError, coverage, infer_type, missing_reason, response_metadata
from survey_ml.harmonization.schema import compare_schemas
from survey_ml.harmonization.settings import validate_rules
from survey_ml.harmonization.transform import standardize, numeric_conversion
from survey_ml.ingestion.io import export_parquet, sha256

HTML = '''<div class="pagebreak"><h3 class="vartitle" id="TEST">TEST - Example</h3><dl>
<dt>Variable Name:</dt><dd>TEST</dd><dt>SAS Label:</dt><dd>Example response</dd>
<dt>English Text:</dt><dd>Did the event occur?</dd><dt>Target:</dt><dd>Adults</dd></dl>
<table class="values"><tr><td>1</td><td>Yes</td><td>1</td><td>1</td><td></td></tr>
<tr><td>2</td><td>No</td><td>1</td><td>2</td><td>NEXT</td></tr>
<tr><td>9</td><td>Don't know</td><td>1</td><td>3</td><td></td></tr></table></div>'''


def meta(kind="nominal", labels=None, missing=None, rule=None):
    return {"semantic_type": kind, "semantic_type_basis": "Synthetic documented definition",
            "value_labels": labels or {}, "missing_codes": missing or {}, "response_ranges": [],
            "value_table_complete": labels is not None, "unresolved": [], "documentation_status": "verified",
            "transformation_rule": rule or {}, "documentation_issues": []}


def dictionary(variables):
    return {"source": "synthetic", "release": "1", "variables": variables}


def test_html_metadata_and_skip_extraction():
    record = parse_nhanes_html(HTML)["TEST"]
    assert record["eligibility"] == "Adults"
    assert record["missing_codes"] == {"9": "unknown"}
    assert record["skip_patterns"] == [{"code": "2", "skip_to": "NEXT"}]
    assert infer_type(record)[0] == "binary"


def test_sas_is_parsed_not_executed():
    text = '''proc format; VALUE SA001X
1 = "1 Yes"
2 = "2 No"
7 = "7 Refused"
; label TEST = "Example"; format TEST SA001X.; run;'''
    record = parse_nhis_sas(text)["TEST"]
    assert record["value_labels"]["1"] == "Yes"
    assert record["missing_codes"] == {"7": "refused"}


def test_release_specific_sas_encoding(tmp_path):
    from survey_ml.harmonization.documentation import load_documentation

    path = tmp_path / "example.sas"
    path.write_bytes('label TEST = "Example®"; format TEST SA001X.;'.encode("cp1252"))
    spec = {"path": path, "format": "nhis_sas"}
    with pytest.raises(UnicodeDecodeError):
        load_documentation(spec)
    assert load_documentation({**spec, "encoding": "cp1252"})["TEST"]["label"] == "Example®"


def test_pdf_metadata_and_response_ranges():
    text = '''Variable: TEST
Data Type: Numeric
Description: Recorded count
Universe: ALL=1
Universe Description: All participants
Notes: A documented note.
Unweighted frequencies:
TEST Recorded count
Code Description Frequency Percent
01-24 1-24 hours 90 90.00
97 Refused 10 10.00
Frequency Missing: 0'''
    name, record = parse_nhis_page(text, 2)
    assert name == "TEST" and record["eligibility"] == "All participants"
    rows, complete = parse_pdf_response_table(text)
    values, ranges, missing, _ = response_metadata(rows)
    assert complete and ranges[0]["maximum"] == "24"
    assert missing == {"97": "refused"}


def test_complete_dictionary_preserves_undocumented_columns(tmp_path):
    doc = tmp_path / "test.html"
    doc.write_text(HTML)
    frame = pd.DataFrame({"TEST": [1], "UNRESOLVED": [2]})
    source = {"dataset_id": "test", "source": "synthetic", "release": "1",
              "column_sources": {c: {"component": "base", "original_name": c} for c in frame},
              "files": [{"component": "base", "filename": "test.csv"}]}
    result = build_dictionary(frame, source, [{"component": "base", "path": doc, "url": "https://www.cdc.gov/example", "format": "nhanes_html"}], {"variables": {}})
    assert set(result["variables"]) == set(frame)
    assert coverage(result) == {"total": 2, "verified": 1, "incomplete": 0, "absent": 1, "documented_percent": 50.0, "verified_percent": 50.0}
    assert result["variables"]["TEST"]["source_file"] == "test.csv"


def test_numeric_storage_does_not_imply_numeric_semantics():
    assert infer_type(meta(labels={"1": "Yes", "2": "No"}))[0] == "binary"
    uncertain = meta()
    uncertain["response_ranges"] = [{"minimum": "0", "maximum": "99"}]
    assert infer_type(uncertain)[0] == "unknown"


def test_variable_specific_missing_codes_and_recovery(tmp_path):
    original = pd.DataFrame({"A": [1.0, 9.0, None], "B": [9.0, 7.0, 99.0]})
    before = original.copy(deep=True)
    d = dictionary({"A": meta(labels={"1": "Yes", "9": "Don't know"}, missing={"9": "unknown"}), "B": meta("continuous")})
    clean, reasons, report = standardize(original, d)
    assert clean.A.isna().tolist() == [False, True, True]
    assert clean.B.tolist() == [9.0, 7.0, 99.0]
    assert reasons.A.tolist() == ["observed", "unknown", "unresolved"]
    assert report["variables"]["A"]["documented_nonresponse"] == 1
    pd.testing.assert_frame_equal(original, before)
    path = tmp_path / "original.parquet"
    export_parquet(original, path)
    fingerprint = sha256(path)
    export_parquet(clean, tmp_path / "standardized.parquet")
    assert sha256(path) == fingerprint
    pd.testing.assert_frame_equal(original, pd.read_parquet(path))


def test_categorical_mapping_preserves_distinctions():
    d = dictionary({"A": meta("binary", {"1": "Present", "2": "Absent"}, rule={"category_map": {"1": "Present", "2": "Absent"}})})
    result, _, _ = standardize(pd.DataFrame({"A": [1.0, 2.0, None]}), d)
    assert result.A.iloc[:2].tolist() == ["Present", "Absent"]
    assert result.A.cat.ordered is False


def test_ordered_categories_require_complete_order():
    frame = pd.DataFrame({"A": [1, 2, 3]})
    m = meta("ordinal", {"1": "Low", "2": "Medium", "3": "High"}, rule={"category_order": ["1", "2", "3"]})
    result, _, _ = standardize(frame, dictionary({"A": m}))
    assert result.A.cat.ordered
    m["transformation_rule"]["category_order"] = ["1", "2"]
    result, _, report = standardize(frame, dictionary({"A": m}))
    pd.testing.assert_frame_equal(frame, result)
    assert any("ordering is incomplete" in w for w in report["variables"]["A"]["warnings"])


@pytest.mark.parametrize("values,discrete", [(["1", "bad"], False), (["1.5"], True), (["9007199254740993"], False), (["1.00000000000000000001"], False), (["inf"], False)])
def test_numeric_conversion_rejects_loss(values, discrete):
    with pytest.raises(HarmonizationError):
        numeric_conversion(pd.Series(values, dtype="string"), discrete)


def test_lossless_nullable_numeric_conversion():
    assert numeric_conversion(pd.Series(["1", None, "9"], dtype="string"), True).dtype == "Int64"
    assert numeric_conversion(pd.Series(["1.25", None], dtype="string")).dtype == "Float64"


def test_unit_conversion_and_inverse_audit():
    m = meta("continuous", rule={"unit_conversion": {"from": "cm", "to": "m", "factor": 0.01, "offset": 0}})
    m["units"] = "cm"
    result, _, report = standardize(pd.DataFrame({"A": [100.0, 250.0]}), dictionary({"A": m}))
    assert result.A.tolist() == [1.0, 2.5]
    assert report["operations"][0]["steps"][0]["operation"] == "unit_conversion"


def test_structural_reason_only_applies_to_existing_nulls():
    frame = pd.DataFrame({"FILTER": [2, 2, 1], "A": [None, 5.0, None]})
    d = dictionary({"FILTER": meta("administrative"), "A": meta("continuous", rule={"structural_missing_when": {"column": "FILTER", "equals": "2"}})})
    result, reasons, report = standardize(frame, d)
    assert reasons.A.tolist() == ["structural", "observed", "unresolved"]
    assert result.A.iloc[1] == 5.0
    assert report["variables"]["A"]["structural_missing"] == 1


def test_documented_inapplicable_code():
    m = meta(labels={"1": "Yes", "8": "Not applicable"}, missing={"8": "structural"})
    result, reasons, _ = standardize(pd.DataFrame({"A": [1, 8]}), dictionary({"A": m}))
    assert pd.isna(result.A.iloc[1]) and reasons.A.iloc[1] == "structural"


def test_unknown_codes_and_constants_are_preserved():
    frame = pd.DataFrame({"A": [1, 2, 3], "B": [1, 1, 1], "C": [None, None, None]})
    result, reasons, report = standardize(frame, dictionary({"A": meta("binary", {"1": "Yes", "2": "No"}), "B": meta("unknown"), "C": meta("unknown")}))
    pd.testing.assert_frame_equal(frame, result)
    assert reasons.A.iloc[2] == "unrecognized"
    assert report["variables"]["A"]["unrecognized_codes"] == 1
    assert "Constant variable retained" in report["variables"]["B"]["warnings"]
    assert "Entirely missing variable retained" in report["variables"]["C"]["warnings"]


@pytest.mark.parametrize("kind", ["identifier", "survey_weight", "survey_design", "administrative", "temporal"])
def test_protected_variables_unchanged(kind):
    frame = pd.DataFrame({"A": pd.Series(["0001", "0009"], dtype="string")})
    result, _, _ = standardize(frame, dictionary({"A": meta(kind, {"9": "Don't know"}, {"9": "unknown"})}))
    pd.testing.assert_frame_equal(frame, result)


@pytest.mark.parametrize("rule", [{"semantic_type": "magic"}, {"category_map": {"1": "same", "2": "same"}}, {"semantic_type": "identifier", "category_order": ["1"]}, {"category_order": ["1", "1"]}, {"unit_conversion": {"from": "cm", "to": "m", "factor": 0, "offset": 0}}])
def test_invalid_rules(rule):
    with pytest.raises(ConfigurationError):
        validate_rules({"schema_version": 1, "variables": {"A": {"justification": "synthetic", **rule}}})


def test_schema_comparison_never_assumes_equivalence():
    left = dictionary({"A": meta("continuous")})
    right = deepcopy(left)
    right["release"] = "2"
    right["variables"]["B"] = right["variables"].pop("A")
    right["variables"]["B"]["units"] = "mm"
    result = compare_schemas(left, right, [{"left": "A", "right": "B", "justification": "Documented rename"}])
    assert "units" in result["comparisons"][0]["differences"]
    assert result["comparisons"][0]["safe_to_pool"] is False
    assert result["release_identity_required"]
    right["source"] = "other"
    with pytest.raises(HarmonizationError):
        compare_schemas(left, right)


def test_dictionary_schema_loss_rejected():
    with pytest.raises(HarmonizationError):
        standardize(pd.DataFrame({"A": [1], "B": [2]}), dictionary({"A": meta()}))


def test_pdf_empty_fields_do_not_swallow_next_label():
    _, record = parse_nhis_page("Variable: TEST\nQuestion Text: \n\n    Description: Example\n\n    Universe: All\n    Universe Description: Everyone\nUnweighted frequencies:", 1)
    assert record["description"] == "Example"
    assert record["eligibility"] == "Everyone"


def test_suspected_source_decoding_artifacts_are_not_silently_fixed():
    frame = pd.DataFrame({"A": [5.397605346934028e-79, 1.0]})
    result, _, report = standardize(frame, dictionary({"A": meta("nominal", {"0": "Zero", "1": "One"})}))
    pd.testing.assert_frame_equal(result, frame)
    assert any("decoding artifacts" in w for w in report["variables"]["A"]["warnings"])
