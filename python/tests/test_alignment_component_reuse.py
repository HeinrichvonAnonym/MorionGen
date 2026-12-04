import pytest
from motiogen.evalkit.alignment.component_reuse import native_model_tree, numerical_ast


def model(native='1 2 3', optical='2 3 4', limit='0 1'):
    return f'''<OpenSimDocument><Model><JointSet><range>{limit}</range></JointSet>
      <MarkerSet><objects>
      <Marker name="Body__p"><location>{native}</location></Marker>
      <Marker name="Body__optical_RBAK"><location>{optical}</location></Marker>
      </objects></MarkerSet></Model></OpenSimDocument>'''


def test_only_optical_sites_can_change_under_this_reuse_proof():
    baseline = native_model_tree(model())
    assert baseline == native_model_tree(model(optical='0 0 0'))
    assert baseline != native_model_tree(model(native='0 0 0'))
    assert baseline != native_model_tree(model(limit='-1 1'))
    with pytest.raises(ValueError):
        native_model_tree('<Model/>')


def test_runtime_defaults_globals_and_imports_cannot_hide_as_reporting_changes():
    path = 'utils/motiogen/evalkit/alignment/quantized_frames.py'
    old = 'import numpy as np\nBOUND=1\ndef evaluate(x=2): return x+BOUND\ndef summarize(): return 1\n'
    assert numerical_ast(old, path) == numerical_ast(old.replace('summarize(): return 1', 'summarize(): return 8'), path)
    for changed in (old.replace('x+BOUND', 'x-BOUND'), old.replace('BOUND=1', 'BOUND=2'),
                    old.replace('x=2', 'x=3'), old.replace('as np', 'as other')):
        assert numerical_ast(old, path) != numerical_ast(changed, path)
    # A function with the same name in an unapproved module is not exempted.
    assert numerical_ast(old, 'other.py') != numerical_ast(old.replace('return 1', 'return 8'), 'other.py')
    with pytest.raises(ValueError, match='definition-time'):
        numerical_ast(old.replace('def summarize()', '@mutate_globals\ndef summarize()'), path)
