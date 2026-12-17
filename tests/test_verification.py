"""Regression and public-CLI integration checks added by the Stages 0-3 audit."""

import json
from pathlib import Path
import subprocess
import sys
import tomllib

import pandas as pd
import pytest

from survey_ml.classification import load_task_by_id, TaskError
from survey_ml.ingestion.io import load_table, sha256
from survey_ml.workflow import write_toml


def test_xport_zero_missing_negative_and_small_nonzero(xpt_writer, tmp_path):
    values = [0., 1., -2., None, 1e-75, 99.]
    path = xpt_writer(tmp_path/'zeros.xpt', ['ID','VALUE'], [(i+1,v) for i,v in enumerate(values)])
    digest = sha256(path)
    frame = load_table(path, {'format':'xpt'})
    assert frame.VALUE.iloc[0] == 0.
    assert frame.VALUE.iloc[1:3].tolist() == [1.,-2.]
    assert pd.isna(frame.VALUE.iloc[3])
    assert frame.VALUE.iloc[4] == pytest.approx(1e-75, rel=1e-14, abs=0)
    assert frame.VALUE.iloc[5] == 99.
    assert frame.attrs['decoding']['verified_zero_counts'] == {'VALUE':1}
    assert sha256(path) == digest


def test_xport_special_missing_not_zero(xpt_writer,tmp_path):
    path=xpt_writer(tmp_path/'special.xpt',['ID','VALUE'],[(1,0),(2,None),(3,None)])
    import pandas as pd
    with pd.read_sas(path,format='xport',iterator=True) as reader:
        start,width=reader.record_start,reader.record_length
    raw=bytearray(path.read_bytes())
    raw[start+width+8]=0x41  # SAS .A
    raw[start+2*width+8]=0x5f  # SAS ._
    path.write_bytes(raw)
    frame=load_table(path,{'format':'xpt'})
    assert frame.VALUE.iloc[0] == 0
    assert frame.VALUE.iloc[1:].isna().all()


@pytest.fixture
def csv_workflow(tmp_path):
    raw=tmp_path/'raw'; raw.mkdir()
    frame=pd.DataFrame({'measurement':[99 if i==1 else '' if i==3 else -9 if i==4 else i for i in range(62)],
                        'shade':['1','9','']*20+['1','9'],
                        'outcome':['case']*20+['control']*40+['R']*2})
    frame.to_csv(raw/'sample.csv',index=False)
    records={
        'measurement': {'label':'Synthetic measurement','description':'Fixture quantity; 99 is valid; -9 is missing','eligibility':'All fixture records',
                        'responses':[{'code':'0 to 100','label':'Range of values'},{'code':'-9','label':'Not available'}]},
        'shade': {'label':'Synthetic shade','description':'Two unordered codes, including legitimate 9','eligibility':'All fixture records',
                  'responses':[{'code':'1','label':'Red'},{'code':'9','label':'Blue'}]},
        'outcome': {'label':'Synthetic outcome','description':'Generated status, not a medical diagnosis','eligibility':'All fixture records',
                    'responses':[{'code':'case','label':'Case'},{'code':'control','label':'Control'},{'code':'R','label':'Refused'}]}}
    (raw/'dictionary.json').write_text(json.dumps({'variables':records}))
    inventory={'source':'tabular_csv','release':'fixture_v1','files':[{'filename':'sample.csv','structure':'respondent'}]}
    (tmp_path/'inventory.json').write_text(json.dumps(inventory))
    write_toml(tmp_path/'rules.toml',{'schema_version':1,'source':'tabular_csv','release':'fixture_v1',
                                    'variables':{'measurement':{'semantic_type':'continuous','justification':'Synthetic numerical fixture definition'}}})
    source={'schema_version':1,'survey':{'name':'tabular_csv','release':'fixture_v1','raw_dir':'raw'},
            'experiment':{'name':'source_independence','random_seed':12},
            'ingestion':{'dataset_id':'external_fixture','base_component':'sample','output_dir':'unused/ingested',
                         'report_dir':'unused/reports','inventory_path':'inventory.json',
                         'components':[{'id':'sample','filename':'sample.csv','format':'csv','structure':'respondent','documentation_url':'local:dictionary.json'}]},
            'harmonization':{'input_path':'unused/ingested/external_fixture.parquet','source_manifest':'unused/manifest.json',
                             'output_dir':'unused/standardized','report_dir':'unused/harmonization','dictionary_path':'unused/metadata.json','rules_path':'rules.toml',
                             'documents':[{'component':'sample','path':'raw/dictionary.json','format':'variable_json','url':'local:dictionary.json'}]}}
    task={'task':{'dataset_id':'external_status','version':'1','population':'All synthetic records','relationship':'Same fixture source',
                  'survey_design':'Not a survey; no weights or cycles','output_dir':'unused/tasks'},
          'source':{'name':'tabular_csv','release':'fixture_v1','source_group_id':'external_fixture',
                    'input_path':'unused/standardized/data.parquet','original_path':'unused/ingested/data.parquet',
                    'missingness_path':'unused/standardized/reasons.parquet','dictionary_path':'unused/metadata/dictionary.json','manifest_path':'unused/provenance/manifest.json'},
          'target':{'variable':'outcome','meaning':'Synthetic status','label_kind':'synthetic','documentation_url':'local:dictionary.json',
                    'mapping':{'case':1,'control':0},'excluded_codes':{'R':'refused'},'missing_policy':'exclude','unmapped_policy':'error'},
          'features':{'include':['measurement','shade'],'rationale':'Independent generated predictors','default_exclusion':'Not a predictor','leakage_review':'No target derived predictors'},
          'split':{'method':'stratified','seed':12,'test_size':.2}}
    write_toml(tmp_path/'source.toml',source)
    write_toml(tmp_path/'task.toml',task)
    return tmp_path


def run_cli(root, output):
    return subprocess.run([sys.executable,'-m','survey_ml','run-pipeline','--survey-config',str(root/'source.toml'),
                           '--task-config',str(root/'task.toml'),'--output-dir',str(output)],
                          cwd=root,capture_output=True,text=True)


def test_question_batch_build_skip_failure_and_no_overwrite(csv_workflow, monkeypatch):
    """Exercise the public command against freshly prepared synthetic source tables."""
    from survey_ml.cli import main
    from survey_ml.classification.settings import load_definition
    from survey_ml.workflow import run_pipeline

    root = csv_workflow
    monkeypatch.chdir(root)
    run_pipeline(root / 'source.toml', root / 'task.toml', root / 'prepared')
    config, _ = load_definition(root / 'prepared/configs/classification.toml')
    group = 'tabular_csv_fixture_v1'
    dataset_id = f'{group}_asthma_core6'
    config['task']['dataset_id'] = dataset_id
    config['source']['source_group_id'] = group
    write_toml(root / 'configs/classification' / f'{dataset_id}.toml', config)
    matrix = root / 'docs/inventories/prediction_question_matrix.tsv'
    matrix.parent.mkdir(parents=True)
    matrix.write_text('question\tsurvey\trelease\ttarget\tshared_predictors\tstatus\n'
                      'asthma\ttabular_csv\tmissing\toutcome\tmeasurement shade\tcore6_prepared\n'
                      'asthma\ttabular_csv\tfuture\toutcome\tmeasurement shade\tcandidate\n'
                      'asthma\ttabular_csv\tfixture_v1\toutcome\tmeasurement shade\tcore6_prepared\n'
                      'diabetes\ttabular_csv\tfixture_v1\toutcome\tmeasurement shade\tcore6_prepared\n')
    args = ['build-question', 'asthma', '--output-dir', 'batch']
    assert main(args) == 2
    inventory = root / 'batch/inventory.json'
    report = json.loads(inventory.read_text())
    assert report['status'] == 'failed'
    failed, skipped, built = report['releases']
    assert failed['status'] == 'failed' and 'missing' in failed['reason']
    assert skipped['status'] == 'skipped' and skipped['reason']
    assert built['status'] == 'built' and built['source_rows'] == 62
    assert built['observations'] == built['train'] + built['test'] == 60
    assert built['class_counts'] == {'0': 40, '1': 20}
    assert built['exclusion_counts']['target_missing:refused'] == 2
    assert built['missing_by_feature']['measurement'] == 2
    assert load_task_by_id(dataset_id, root / 'batch/classification').dataset_id == dataset_id
    digest = sha256(inventory)
    assert main(args) == 2 and sha256(inventory) == digest
    extended_args = ['build-question', 'asthma', '--predictor-set', 'extended10', '--output-dir', 'extended']
    assert main(extended_args) == 2 and not (root / 'extended').exists()
    config['task']['dataset_id'] = f'{group}_asthma_extended10'
    config['split']['profile_columns'] = ['measurement']
    write_toml(root / 'configs/classification' / f'{group}_asthma_extended10.toml', config)
    matrix.write_text('question\tsurvey\trelease\ttarget\tshared_predictors\tsurvey_specific_predictors\t'
                      'other_diagnosis_predictors\tstatus\textended10_status\n'
                      'asthma\ttabular_csv\tfixture_v1\toutcome\tmeasurement\tshade\t\tcore6_prepared\textended10_prepared\n')
    assert main(extended_args) == 0
    report = json.loads((root / 'extended/inventory.json').read_text())
    assert report['predictor_set'] == 'extended10' and report['releases'][0]['status'] == 'built'


def test_unrelated_csv_entire_public_cli_pipeline(csv_workflow):
    root=csv_workflow
    digest=sha256(root/'raw/sample.csv')
    for name in ('run_a','run_b'):
        result=run_cli(root,root/name)
        assert result.returncode == 0, result.stderr
    a=load_task_by_id('external_status',root/'run_a/classification')
    b=load_task_by_id('external_status',root/'run_b/classification')
    assert a.X.shape == (60,2) and a.y.value_counts().to_dict() == {0:40,1:20}
    assert a.X.measurement.isna().sum() == 2
    assert 99 in a.X.measurement.values
    assert a.X.shade.eq('9').sum() == 20
    assert a.feature_types == {'measurement':'continuous','shade':'binary'}
    assert len(a.audit) == 62 and a.metadata['exclusion_counts']['target_missing:refused'] == 2
    assert list(a.observations) == ['source_position']
    assert all('row:' in identity for identity in a.X.index)
    pd.testing.assert_frame_equal(a.X,b.X)
    pd.testing.assert_series_equal(a.y,b.y)
    pd.testing.assert_series_equal(a.splits,b.splits)
    assert sha256(root/'raw/sample.csv') == digest
    before=sha256(root/'run_a/classification/external_status/X.parquet')
    repeated=run_cli(root,root/'run_a')
    assert repeated.returncode == 2 and 'already exists' in repeated.stderr
    assert sha256(root/'run_a/classification/external_status/X.parquet') == before
    from survey_ml.classification import list_tasks
    config_dir=root/'task_definitions'; config_dir.mkdir()
    (config_dir/'external.toml').write_text((root/'run_a/configs/classification.toml').read_text())
    assert list_tasks(config_dir)[0]['dataset_id']=='external_status'
    configured=load_task_by_id('external_status',config_dir=config_dir)
    pd.testing.assert_frame_equal(a.X,configured.X,check_exact=True)
    with pytest.raises(TaskError,match='not configured'):
        load_task_by_id('absent_task',config_dir=config_dir)


def test_release_workflow_prepares_once_for_multiple_tasks(csv_workflow):
    """Multiple task templates bind to one freshly produced Stage 2 manifest."""
    from survey_ml.workflow import run_release_pipeline
    from survey_ml.classification.settings import load_definition

    root = csv_workflow
    alternate, _ = load_definition(root / "task.toml")
    alternate["task"]["dataset_id"] = "external_status_copy"
    write_toml(root / "task_copy.toml", alternate)

    report, report_path = run_release_pipeline(
        root / "source.toml",
        [root / "task.toml", root / "task_copy.toml"],
        root / "release_prepared",
    )

    assert report["status"] == "success"
    assert report_path.exists()
    assert set(report["task_bundles"]) == {"external_status", "external_status_copy"}
    assert len(report["tasks"]) == 2
    for dataset_id, bundle in report["task_bundles"].items():
        assert load_task_by_id(dataset_id, Path(bundle).parent).dataset_id == dataset_id
    generated = root / "release_prepared/configs"
    first = generated / "external_status.toml"
    second = generated / "external_status_copy.toml"
    assert first.exists() and second.exists()
    with first.open("rb") as stream:
        first_config = tomllib.load(stream)
    with second.open("rb") as stream:
        second_config = tomllib.load(stream)
    assert first_config["source"]["manifest_path"] == second_config["source"]["manifest_path"]


def test_csv_workflow_missing_source_fails_with_manifest(csv_workflow):
    root=csv_workflow
    (root/'raw/sample.csv').rename(root/'raw/saved.csv')
    result=run_cli(root,root/'failed')
    assert result.returncode == 2 and 'Missing source file' in result.stderr
    assert json.loads((root/'failed/workflow.json').read_text())['status'] == 'failed'


def test_id_loader_rejects_traversal():
    with pytest.raises(TaskError,match='Invalid dataset_id'):
        load_task_by_id('../unsafe')


def test_adapter_cannot_mutate_base_values(csv_workflow,monkeypatch):
    from survey_ml.ingestion.adapters import SingleCSVAdapter
    from survey_ml.ingestion.pipeline import run_ingestion
    from survey_ml.config import load_config
    from survey_ml.ingestion.errors import IngestionError
    class MutatingAdapter(SingleCSVAdapter):
        def assemble(self,tables,settings):
            result=super().assemble(tables,settings)
            result.frame.iloc[0,0]='999'
            return result
    monkeypatch.setattr('survey_ml.ingestion.pipeline.get_adapter',lambda _:MutatingAdapter())
    path=csv_workflow/'source.toml'
    with pytest.raises(IngestionError,match='base variables or values'):
        run_ingestion(load_config(path),path)


@pytest.mark.parametrize('value',[[],{'variables':{}},{'variables':{'x':{'label':'x','description':'x','eligibility':'all','responses':[{'code':1,'label':'yes'}]}}}])
def test_invalid_external_dictionary_is_actionable(tmp_path,value):
    from survey_ml.harmonization.documentation import load_documentation
    from survey_ml.harmonization.metadata import HarmonizationError
    path=tmp_path/'bad.json'; path.write_text(json.dumps(value))
    with pytest.raises(HarmonizationError,match='variable_json'):
        load_documentation({'path':path,'format':'variable_json'})


@pytest.mark.integration
@pytest.mark.parametrize('source,dataset',[('nhanes_final','nhanes_2017_2018'),('nhis_final','nhis_2024')])
def test_actual_source_preparation_repeats_exactly_and_audits_harmonization(source,dataset):
    from survey_ml.harmonization.metadata import PROTECTED, code_key
    project=Path(__file__).resolve().parents[1]
    roots=[project/'data/verification'/f'{source}_{run}' for run in ('a','b')]
    workflows=[json.loads((r/'workflow.json').read_text()) for r in roots]
    assert all(w['status']=='success' for w in workflows)
    for folder,filename in [('ingested',dataset+'.parquet'),('standardized',dataset+'.parquet'),
                            ('standardized',dataset+'.missingness.parquet')]:
        pd.testing.assert_frame_equal(pd.read_parquet(roots[0]/folder/filename),pd.read_parquet(roots[1]/folder/filename),check_exact=True)
    manifest=json.loads(Path(workflows[0]['stages']['harmonization']).read_text())
    d=json.loads(Path(manifest['dictionary']['path']).read_text())
    report=json.loads(Path(manifest['quality_report']['path']).read_text())
    original=pd.read_parquet(manifest['input_path'])
    standard=pd.read_parquet(manifest['standardized']['path'])
    assert len(d['variables']) == len(original.columns)
    for col,meta in d['variables'].items():
        if meta['semantic_type'] in PROTECTED:
            pd.testing.assert_series_equal(original[col],standard[col],check_exact=True)
        added=original[col].notna() & standard[col].isna()
        allowed=original[col].map(lambda v:code_key(v) if pd.notna(v) else None).isin(meta['missing_codes'])
        assert not (added & ~allowed).any()
        assert int(standard[col].isna().sum()) == report['variables'][col]['after_missing']
        assert int(added.sum()) == sum(o.get('count',0) for o in report['variables'][col]['operations'] if o['operation']=='documented_missing_code')
    if source.startswith('nhanes'):
        legacy=pd.read_parquet(project/'data/harmonized'/f'{dataset}.parquet')
        count=0
        for col in original:
            changed=original[col].ne(legacy[col]) & ~(original[col].isna() & legacy[col].isna())
            assert original.loc[changed,col].eq(0).all()
            assert legacy.loc[changed,col].eq(5.397605346934028e-79).all()
            count+=int(changed.sum())
        assert count==19626
        assert str(standard.RIDAGEYR.dtype)=='Int64'
    else:
        assert d['variables']['AGEP_A']['semantic_type']==d['variables']['SLPHOURS_A']['semantic_type']=='discrete'
        assert str(standard.AGEP_A.dtype)==str(standard.SLPHOURS_A.dtype)=='Int64'
        assert standard.AGEP_A.dropna().between(18,85).all()
        assert standard.SLPHOURS_A.dropna().between(1,24).all()


@pytest.mark.integration
def test_audit_preserves_all_preexisting_artifacts():
    root=Path(__file__).resolve().parents[1]
    snapshot=json.loads((root/'outputs/verification_preservation_before.json').read_text())
    assert len(snapshot)==66
    # The snapshot predates retirement of the two original classification exports.
    for name, digest in snapshot.items():
        path = Path(name)
        retired = (path.parent == Path('data/classification') and path.name == 'inventory.json'
                   or path.parent.parent == Path('data/classification')
                   and path.parent.name in {'nhanes_2017_2018_diabetes', 'nhis_2024_diabetes'})
        if retired:
            assert not (root / path).exists()
        else:
            assert sha256(root / path) == digest
