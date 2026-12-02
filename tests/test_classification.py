"""Synthetic contract, leakage, population, split, serialization and CLI tests."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from survey_ml.classification import TaskError, load_task, load_task_set
from survey_ml.classification.build import build_task, summarize
from survey_ml.classification.pipeline import construct, write_inventory
from survey_ml.classification.settings import validate_definition, load_definition, list_definitions
from survey_ml.classification.storage import save_task
from survey_ml.cli import main
from survey_ml.ingestion.io import sha256


@pytest.fixture
def inputs():
    n = 60
    frame = pd.DataFrame({'id': [f'{i:04d}' for i in range(n)], 'age': [30] * n,
                          'diagnosis': ['1'] * 20 + ['2'] * 40,
                          'measure': pd.Series(np.arange(n), dtype='Float64'),
                          'category': pd.Categorical(['a', 'b', None] * 20),
                          'weight': [1.] * n, 'family': [f'f{i//2}' for i in range(n)]})
    frame.loc[3, 'measure'] = pd.NA
    types = {'id':'identifier','age':'discrete','diagnosis':'binary','measure':'continuous',
             'category':'nominal','weight':'survey_weight','family':'identifier'}
    dictionary = {'variables': {c: {'semantic_type': types[c], 'documentation_status':'verified',
                                   'value_labels': {'1':'Yes','2':'No','3':'Borderline'},
                                   'missing_codes': {'7':'refused'}, 'component':'synthetic'} for c in frame}}
    config = {'task': {'dataset_id':'synthetic_diabetes','version':'1','population':'Adults',
                       'relationship':'Same source respondents','survey_design':'No survey design'},
              'source': {'name':'external','release':'v1','source_group_id':'external_v1','identifier':'id'},
              'target': {'variable':'diagnosis','meaning':'Synthetic diagnosis','label_kind':'synthetic',
                         'documentation_url':'https://example.org/synthetic','mapping':{'1':1,'2':0},
                         'excluded_codes':{'3':'borderline','7':'refused'},'missing_policy':'exclude','unmapped_policy':'error'},
              'features': {'include':['measure','category'],'rationale':'Synthetic predictors',
                           'default_exclusion':'Not selected','leakage_review':'No target-derived fields'},
              'eligibility':[{'column':'age','operator':'ge','value':20,'reason':'under_20_or_missing'}],
              'split': {'method':'stratified','seed':42,'test_size':.2}}
    return frame, dictionary, config


def build(inputs, **kwargs):
    return build_task(*inputs, **kwargs)


def test_population_targets_missingness_and_originals(inputs):
    f, d, c = inputs
    f.loc[0,'age'] = 19
    f.loc[1,'diagnosis'] = '3'
    f.loc[2,'diagnosis'] = None
    before = f.copy(deep=True)
    task = build(inputs)
    assert len(task.X) == 57
    assert task.y.value_counts().to_dict() == {0:40, 1:17}
    assert task.X['measure'].isna().sum() == 1
    assert task.metadata['exclusion_counts'] == {'included':57,'under_20_or_missing':1,'target:borderline':1,'target_missing:unresolved':1}
    assert task.audit.loc['external_v1:0001','original_target'] == '3'
    assert len(task.audit) == 60
    assert 'id' not in task.X and 'weight' not in task.X
    assert task.observations['id'].str.len().eq(4).all()
    positions = task.observations['source_position'].to_numpy()
    expected = f.iloc[positions][['measure','category']].copy()
    expected.index = task.X.index
    pd.testing.assert_frame_equal(expected, task.X)
    pd.testing.assert_frame_equal(f,before)


def test_unmapped_target_fails(inputs):
    inputs[0].loc[0,'diagnosis'] = '99'
    with pytest.raises(TaskError, match='unreviewed'):
        build(inputs)


def test_missing_target_reasons_and_unmodified_audit(inputs):
    f, d, c = inputs
    original = f.diagnosis.copy()
    original.iloc[0] = '7'
    f.loc[0,'diagnosis'] = None
    reasons = f.isna().replace({True:'unresolved',False:'observed'})
    reasons.loc[0,'diagnosis'] = 'refused'
    task = build(inputs, original_target=original, reasons=reasons)
    assert task.audit.loc['external_v1:0000','original_target'] == '7'
    assert task.metadata['exclusion_counts']['target_missing:refused'] == 1


@pytest.mark.parametrize('column',['diagnosis','weight','id','family'])
def test_direct_target_and_metadata_leakage(inputs,column):
    inputs[2]['features']['include'].append(column)
    with pytest.raises(TaskError):
        build(inputs)


def test_dependency_leakage(inputs):
    inputs[2]['target']['dependencies'] = ['measure']
    with pytest.raises(TaskError, match='overlaps'):
        build(inputs)


def test_target_alias_detection(inputs):
    inputs[0]['alias'] = inputs[0].diagnosis
    inputs[1]['variables']['alias'] = deepcopy(inputs[1]['variables']['diagnosis'])
    inputs[2]['features']['include'].append('alias')
    with pytest.raises(TaskError,match='restates the target'): build(inputs)


@pytest.mark.parametrize('problem',['duplicate_ids','unverified_predictor','unverified_target','missing_dictionary','bad_alignment'])
def test_source_contract_failures(inputs,problem):
    f,d,c = inputs
    kwargs = {}
    if problem == 'duplicate_ids': f.loc[1,'id'] = f.loc[0,'id']
    elif problem == 'unverified_predictor': d['variables']['measure']['documentation_status'] = 'incomplete'
    elif problem == 'unverified_target': d['variables']['diagnosis']['documentation_status'] = 'incomplete'
    elif problem == 'missing_dictionary': del d['variables']['weight']
    else: kwargs['original_target'] = f.diagnosis.iloc[::-1]
    with pytest.raises(TaskError): build(inputs,**kwargs)


def test_excluded_predictor_overlap(inputs):
    inputs[2]['features']['exclude'] = {'measure':'explicit leakage exclusion'}
    with pytest.raises(TaskError):
        build(inputs)


def test_multiclass_and_original_distribution(inputs):
    inputs[0].loc[40:,'diagnosis'] = '3'
    inputs[2]['target']['mapping']['3'] = 2
    del inputs[2]['target']['excluded_codes']['3']
    task = build(inputs)
    assert task.y.value_counts().to_dict() == {1:20,0:20,2:20}
    for label in [0,1,2]:
        assert task.y[task.splits == 'test'].eq(label).sum() == 4


def test_reproducible_ids_splits_and_train_interface(inputs):
    first, second = build(inputs), build(inputs)
    pd.testing.assert_series_equal(first.splits,second.splits)
    train_X, train_y = first.partition('train')
    test_X, _ = first.partition('test')
    assert train_X.index.equals(train_y.index)
    assert not set(train_X.index) & set(test_X.index)
    assert len(train_X)+len(test_X) == len(first.X)
    f,d,c = inputs
    reordered = build_task(f.sample(frac=1,random_state=9),d,c)
    pd.testing.assert_series_equal(first.splits,reordered.splits)
    assert summarize(first)['class_counts'] == {'0':40,'1':20}


@pytest.mark.parametrize('failure',['index','missing_label','single_class','split','groups','types','audit','identity'])
def test_interface_rejects_invalid_tasks(inputs,failure):
    task = build(inputs)
    if failure == 'index': task.y = task.y.iloc[::-1]
    elif failure == 'missing_label': task.y = task.y.astype('Int64'); task.y.iloc[0] = pd.NA
    elif failure == 'single_class': task.y[:] = 0
    elif failure == 'split': task.splits.iloc[0] = 'validation'
    elif failure == 'groups': task.groups[:] = 'one'
    elif failure == 'types': task.feature_types['measure'] = 'identifier'
    elif failure == 'audit': task.audit = task.audit.iloc[1:]
    elif failure == 'identity': task.dataset_id = 'different'
    with pytest.raises(TaskError): task.validate()


def test_group_aware_and_duplicate_profiles(inputs):
    f,d,c = inputs
    c['split'].update(method='group_stratified',group_columns=['family'])
    f.loc[20,['measure','category']] = f.loc[0,['measure','category']]
    task = build(inputs)
    assert task.splits.groupby(task.groups).nunique().max() == 1
    assert task.splits.groupby(task.observations.family).nunique().max() == 1
    assert task.groups.loc['external_v1:0000'] == task.groups.loc['external_v1:0020']
    assert task.metadata['identical_predictor_profile_excess_rows'] == 1
    pd.testing.assert_series_equal(task.splits,build(inputs).splits)


def test_paired_predictor_extension_keeps_reference_grouping(inputs):
    frame, _, config = inputs
    frame.loc[20, ['measure', 'category']] = frame.loc[0, ['measure', 'category']]
    baseline = build(inputs)
    frame.loc[20, 'age'] = 45
    config['split']['profile_columns'] = ['measure', 'category']
    config['features']['include'].append('age')
    extended = build(inputs)
    pd.testing.assert_series_equal(extended.groups, baseline.groups)
    pd.testing.assert_series_equal(extended.splits, baseline.splits)
    assert extended.metadata['identical_predictor_profile_excess_rows'] == 0
    config['split']['profile_columns'] = ['diagnosis']
    with pytest.raises(TaskError, match='profile_columns'):
        build(inputs)


def test_automatic_duplicate_grouping(inputs):
    f,d,c = inputs
    f.loc[20,['measure','category']] = f.loc[0,['measure','category']]
    task = build(inputs)
    assert task.splits.loc['external_v1:0000'] == task.splits.loc['external_v1:0020']
    assert task.metadata['split']['actual_method'].startswith('group_shuffle')


def test_small_classes_fail_explicitly(inputs):
    inputs[0]['diagnosis'] = ['1'] + ['2']*59
    with pytest.raises(TaskError,match='at least two observations'): build(inputs)


def test_imbalanced_feasible_classes(inputs):
    inputs[0]['diagnosis'] = ['1']*2 + ['2']*58
    inputs[2]['split']['test_size'] = .5
    task = build(inputs)
    assert set(task.y[task.splits=='test']) == {0,1}
    assert task.y.sum() == 2


def test_infeasible_groups_fail(inputs):
    inputs[0]['family'] = inputs[0].diagnosis
    inputs[2]['split'].update(method='group_stratified',group_columns=['family'])
    with pytest.raises(TaskError,match='No feasible group split'): build(inputs)


def test_no_identifier_external_frame(inputs):
    del inputs[2]['source']['identifier']
    task = build(inputs,provenance={'input_sha256':'abc123'})
    assert all('abc123:row:' in x for x in task.X.index)
    with pytest.raises(TaskError,match='input_sha256'): build(inputs)


def test_artifact_guard(inputs):
    inputs[2]['features']['reject_tiny_numeric'] = True
    inputs[0].loc[0,'measure'] = 5.397605346934028e-79
    with pytest.raises(TaskError,match='tiny source values'): build(inputs)


def test_valid_tiny_measurement_preserved_by_default(inputs):
    inputs[0].loc[0,'measure'] = 1e-75
    task = build(inputs)
    assert task.X.loc['external_v1:0000','measure'] == 1e-75


def test_duplicate_predictors_reported_not_removed(inputs):
    inputs[0]['duplicate'] = inputs[0]['measure']
    inputs[1]['variables']['duplicate'] = deepcopy(inputs[1]['variables']['measure'])
    inputs[2]['features']['include'].append('duplicate')
    task = build(inputs)
    assert task.metadata['exact_equivalent_predictor_pairs'] == [['measure','duplicate']]
    assert len(task.X.columns) == 3


@pytest.mark.parametrize('section,key,value',[
    ('task','dataset_id','../unsafe'),('task','version',''),('split','seed',True),
    ('split','seed',-1),('split','test_size',1),('split','method','random'),
    ('target','mapping',{'1':0}),('target','mapping',{'1':1,'1.0':0}),
    ('target','mapping','invalid'),('features','risk_evidence',[]),
    ('target','missing_policy','impute'),('target','unmapped_policy','drop'),
    ('features','include',[]),('features','include',['measure','measure'])])
def test_invalid_definitions(inputs,section,key,value):
    inputs[2][section][key] = value
    with pytest.raises(TaskError): validate_definition(inputs[2])


def test_load_task_set_filters_and_validates_every_bundle(inputs, tmp_path):
    matrix = tmp_path / 'matrix.tsv'
    matrix.write_text('question\tsurvey\trelease\tstatus\textended10_status\n'
                      'asthma\texternal\tv1\tcore6_prepared\textended10_prepared\n'
                      'asthma\texternal\tv2\tcandidate\tcandidate\n')
    ids = ['external_v1_asthma_core6', 'external_v1_asthma_extended10']
    for dataset_id in ids:
        inputs[2]['task']['dataset_id'] = dataset_id
        save_task(build(inputs), tmp_path / dataset_id)
    filters = dict(survey='external', release='v1', matrix=matrix, root=tmp_path)
    tasks = load_task_set(**filters)
    assert list(tasks) == ids and all(k == task.dataset_id for k, task in tasks.items())
    assert list(load_task_set(question='asthma', predictor_set='extended10', **filters)) == ids[1:]
    assert list(load_task_set(ids[::-1], root=tmp_path)) == ids[::-1]
    with pytest.raises(TaskError, match='No datasets'):
        load_task_set(release='v2', matrix=matrix, root=tmp_path)
    with pytest.raises(TaskError, match='unique'):
        load_task_set(ids + ids, root=tmp_path)
    with pytest.raises(TaskError, match='filters'):
        load_task_set(ids, **filters)
    (tmp_path / ids[-1] / 'X.parquet').write_bytes(b'changed')
    with pytest.raises(TaskError, match='checksum'):
        load_task_set(**filters)


def test_parquet_reload_checksums_and_metadata(inputs,tmp_path):
    task = build(inputs)
    out = save_task(task,tmp_path/'task')
    restored = load_task(out)
    pd.testing.assert_frame_equal(task.X,restored.X)
    pd.testing.assert_series_equal(task.y,restored.y)
    pd.testing.assert_series_equal(task.splits,restored.splits)
    pd.testing.assert_frame_equal(task.audit,restored.audit)
    assert restored.metadata == task.metadata
    with pytest.raises(TaskError,match='already exists'): save_task(task,out)
    with (out/'X.parquet').open('ab') as stream: stream.write(b'corrupt')
    with pytest.raises(TaskError,match='checksum'): load_task(out)


def test_bundle_loader_reports_invalid_inventory_and_preserves_groups(inputs, tmp_path):
    directory = save_task(build(inputs), tmp_path / "task")
    path = directory / "metadata.json"
    metadata = json.loads(path.read_text())
    del metadata["files"]["groups.parquet"]
    path.write_text(json.dumps(metadata))
    with pytest.raises(TaskError, match="omits saved groups"):
        load_task(directory)
    metadata["files"] = list(metadata["files"])
    path.write_text(json.dumps(metadata))
    with pytest.raises(TaskError, match="Invalid task bundle metadata"):
        load_task(directory)


def toml_text(config):
    lines=[]
    def table(name,value):
        lines.append('['+name+']')
        for key,val in value.items():
            if not isinstance(val,dict): lines.append(json.dumps(key)+' = '+json.dumps(val))
        for key,val in value.items():
            if isinstance(val,dict): table(name+'.'+key,val)
    for name,value in config.items():
        if name != 'eligibility': table(name,value)
    for rule in config.get('eligibility',[]):
        lines.append('[[eligibility]]')
        lines.extend(json.dumps(k)+' = '+json.dumps(v) for k,v in rule.items())
    return '\n'.join(lines)


@pytest.fixture
def file_inputs(inputs,tmp_path):
    f,d,c = inputs
    source = tmp_path/'source'; source.mkdir()
    f.to_parquet(source/'input.parquet')
    f.to_parquet(source/'original.parquet')
    f.isna().replace({True:'unresolved',False:'observed'}).to_parquet(source/'reasons.parquet')
    (source/'dictionary.json').write_text(json.dumps(d))
    manifest = {'stage':2,'status':'success','source':'external','release':'v1',
                'input_sha256':sha256(source/'original.parquet'),
                'standardized':{'sha256':sha256(source/'input.parquet')},
                'dictionary':{'sha256':sha256(source/'dictionary.json')},
                'missingness_reasons':{'sha256':sha256(source/'reasons.parquet')}}
    (source/'manifest.json').write_text(json.dumps(manifest))
    for key,name in {'input_path':'input.parquet','original_path':'original.parquet','missingness_path':'reasons.parquet',
                     'dictionary_path':'dictionary.json','manifest_path':'manifest.json'}.items():
        c['source'][key] = 'source/'+name
    c['task']['output_dir'] = 'out'
    path=tmp_path/'task.toml'; path.write_text(toml_text(c))
    return path,c,tmp_path/'out'/c['task']['dataset_id']


def test_toml_construction_and_cli(file_inputs,capsys):
    path,c,out=file_inputs
    assert main(['list-tasks','--config-dir',str(path.parent)]) == 0
    assert main(['validate-task','--config',str(path)]) == 0
    assert main(['run','classification','--config',str(path)]) == 0
    for command in ('task-summary','validate-task-data','inspect-task'):
        assert main([command,'--task-dir',str(out)]) == 0
    assert main(['task-inventory','--task-dir',str(out),'--output',str(out.parent/'inventory.json')]) == 0
    assert main(['build-task','--config',str(path)]) == 2
    assert 'synthetic_diabetes' in capsys.readouterr().out


def test_build_all_cli_and_inventory(file_inputs):
    path,c,out=file_inputs
    assert main(['build-tasks','--config-dir',str(path.parent)]) == 0
    inventory=json.loads((out.parent/'inventory.json').read_text())
    assert inventory['tasks'][0]['observations'] == 60


def test_file_checksum_failure(file_inputs):
    path,c,out=file_inputs
    file=path.parent/'source'/'input.parquet'
    with file.open('ab') as stream: stream.write(b'changed')
    with pytest.raises(TaskError,match='checksum'): construct(path)
    assert not out.exists()


def test_duplicate_config_ids(file_inputs):
    path,c,out=file_inputs
    (path.parent/'second.toml').write_text(path.read_text())
    with pytest.raises(TaskError,match='unique'): list_definitions(path.parent)


def test_output_cannot_overwrite_sources(file_inputs):
    path,c,out=file_inputs
    c['task']['output_dir']='source/classification'
    path.write_text(toml_text(c))
    with pytest.raises(TaskError,match='separate'): load_definition(path)


def test_invalid_config_cli(tmp_path):
    path=tmp_path/'bad.toml'; path.write_text('[task]\ndataset_id="bad"')
    assert main(['validate-task','--config',str(path)]) == 2


def test_definition_validation_does_not_require_data():
    root=Path(__file__).resolve().parents[1]
    definitions = list_definitions(root / 'configs/classification')
    registered = {config['task']['dataset_id'] for _, config, _ in definitions}
    import csv
    with (root / 'docs/inventories/prediction_question_matrix.tsv').open() as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    expected = {
        f"{row['survey']}_{row['release'].replace('-', '_')}_{row['question']}_{variant}"
        for row in rows for variant, field in [('core6', 'status'), ('extended10', 'extended10_status')]
        if row[field] == f'{variant}_prepared'
    }
    assert expected <= registered
    retired = {'nhanes_2015_2016_diabetes', 'nhanes_2017_2018_diabetes',
               'nhis_2023_diabetes', 'nhis_2024_diabetes'}
    assert registered.isdisjoint(retired)
