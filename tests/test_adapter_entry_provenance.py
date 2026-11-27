import yaml

from aether.eval.provenance import executed_adapter_identity


def test_custom_same_name_adapter_records_actual_entry_and_mode(tmp_path):
    entry=tmp_path/'different_entry.py';entry.write_text('pass\n')
    config=tmp_path/'model_config.py';config.write_text('model={}\n')
    adapter=tmp_path/'adapter.yaml'
    adapter.write_text(yaml.safe_dump(dict(name='vad',command=['python',str(entry),str(config)],
        env={'AETHER_VAD_INFERENCE_MODE':'eval'})))
    result=executed_adapter_identity(adapter)
    assert result['inference_mode']=='eval'
    assert {r['path'] for r in result['sources']}=={str(entry.resolve()),str(config.resolve())}
    assert all(r['sha256'] for r in result['sources'])
    assert executed_adapter_identity(None)==dict(sources=[],inference_mode=None)
