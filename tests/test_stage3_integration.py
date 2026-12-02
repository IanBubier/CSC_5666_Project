"""Opt-in checks against local validated source tables and saved Stage 3 bundles."""

from pathlib import Path
import json
import pandas as pd
import pytest
from survey_ml.classification import load_task
from survey_ml.classification.pipeline import construct
from survey_ml.classification.settings import load_definition
from survey_ml.ingestion.io import sha256

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
@pytest.mark.parametrize('dataset,rows,features,positive',[
    ('nhanes_2017_2018',5393,6,876),('nhis_2024',32079,6,3696)])
def test_real_task_source_preservation_reproduction_and_targets(dataset,rows,features,positive):
    path = ROOT/'configs/classification'/f'{dataset}_diabetes_core6.toml'
    config,paths = load_definition(path)
    before={key:sha256(p) for key,p in paths.items() if key!='output_dir'}
    task=construct(path,export=False)
    restored=load_task(paths['output_dir']/task.dataset_id)
    pd.testing.assert_frame_equal(task.X,restored.X)
    pd.testing.assert_series_equal(task.y,restored.y)
    pd.testing.assert_series_equal(task.splits,restored.splits)
    pd.testing.assert_series_equal(task.groups,restored.groups)
    assert task.X.shape == (rows,features)
    assert task.y.sum() == positive
    assert task.metadata['source_inputs_unchanged']
    assert task.splits.groupby(task.groups).nunique().max() == 1
    original=pd.read_parquet(paths['original_path'])
    standardized=pd.read_parquet(paths['input_path'])
    target=config['target']['variable']
    numeric=pd.to_numeric(original[target])
    assert task.audit['original_target'].reset_index(drop=True).equals(original[target])
    if dataset.startswith('nhanes'):
        assert numeric.value_counts().to_dict() == {2.:7816,1.:893,3.:184,9.:4}
        selected=original.RIDAGEYR.ge(20) & numeric.isin([1,2])
        assert not any(c.startswith(('DIQ','DID')) for c in task.X)
        assert not {'LBXGH','LBXGLU','LBDGLUSI','BPXDI1','INDFMPIR'} & set(task.X)
    else:
        assert numeric.value_counts().to_dict() == {2:28891,1:3709,7:18,9:11}
        selected=pd.to_numeric(original.AGEP_A).between(20,85) & numeric.isin([1,2])
        assert not any(c.startswith(('DIB','DIFYR')) for c in task.X)
        assert not {'PREDIB_A','GESDIB_A'} & set(task.X)
    assert int(selected.sum()) == rows
    positions=task.observations.source_position.to_numpy()
    expected=standardized.iloc[positions][list(task.X)].copy()
    expected.index=task.X.index
    pd.testing.assert_frame_equal(expected,task.X)
    assert task.X.isna().sum().sum() > 0
    assert {key:sha256(p) for key,p in paths.items() if key!='output_dir'} == before


@pytest.mark.integration
def test_stage3_preserved_original_downloads_and_earlier_tables():
    before=json.loads((ROOT/'outputs/stage3_input_hashes_before.json').read_text())
    assert len(before) >= 48
    assert all(sha256(ROOT/path)==digest for path,digest in before.items())
