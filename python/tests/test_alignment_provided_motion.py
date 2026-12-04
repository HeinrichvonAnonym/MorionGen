from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.provided_motion import read_coordinates,linear_coupling_evidence,native_oracle_aliases


class ProvidedCoordinates(unittest.TestCase):
    def setUp(self):self.text='Coordinates\nnRows=2\nnColumns=3\ninDegrees=yes\nendheader\ntime angle tx\n0 90 1.25\n.01 180 -2.5\n'

    def test_degree_header_never_converts_translation(self):
        r=read_coordinates(self.text,{'angle':1,'tx':2})
        np.testing.assert_allclose(r['coordinates'][:,0],[np.pi/2,np.pi],atol=0,rtol=0)
        np.testing.assert_array_equal(r['coordinates'][:,1],[1.25,-2.5])
        np.testing.assert_array_equal(r['times'],[0,.01])

    def test_source_coupler_quantization_is_checked_before_expansion(self):
        text='Coordinates\ninDegrees=yes\nendheader\ntime knee beta\n0 49.55520272 0.86490145\n.01 50.01484838 0.87292378\n'
        r=read_coordinates(text,{'knee':1,'beta':3})
        self.assertTrue(linear_coupling_evidence(r,[('beta','knee',1.,0.)])[0]['passed'])
        r['coordinates'][:,1]*=np.pi/180
        self.assertFalse(linear_coupling_evidence(r,[('beta','knee',1.,0.)])[0]['passed'])

    def test_unknown_units_missing_metadata_and_wrong_clock_fail(self):
        for text,types in [(self.text,{'angle':1}), (self.text.replace('inDegrees=yes',''),{'angle':1,'tx':2}),
                           (self.text.replace('.01 180','0 180'),{'angle':1,'tx':2})]:
            with self.assertRaises(ValueError):read_coordinates(text,types)

    def test_coupled_coordinates_retain_native_values_under_degree_header(self):
        text='Coordinates\nnRows=2\nnColumns=3\ninDegrees=yes\nendheader\ntime knee beta\n0 90 1.57079633\n.01 180 3.14159265\n'
        r=read_coordinates(text,{'knee':1,'beta':3})
        np.testing.assert_array_equal(r['coordinates'][:,1],[1.57079633,3.14159265])
        np.testing.assert_allclose(r['coordinates'][:,0],[np.pi/2,np.pi],atol=0,rtol=0)

    def test_oracle_alias_is_reversible_without_numeric_changes(self):
        original=b'<Body name="patella_r"><mass>0.1</mass></Body><CustomJoint name="patellofemoral_r"><socket_child_frame>/bodyset/patella_r</socket_child_frame></CustomJoint>'
        aliased,mapping=native_oracle_aliases(original)
        for old,new in mapping.items():aliased=aliased.replace(new.encode(),old.encode())
        self.assertEqual(aliased,original)
        with self.assertRaises(ValueError):native_oracle_aliases(original+b'oracle_sesamoid_r')


if __name__=='__main__':unittest.main()
