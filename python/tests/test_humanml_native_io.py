import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from motiogen.humanml_io import capture_output, save_features


class NativeIO(unittest.TestCase):
    def test_reference_or_wrong_decoder_output_is_rejected_and_hook_restored(self):
        class Model:
            def feats2joints(self, features):
                return features[:, :, :66].reshape(1, -1, 22, 3)
        model = Model(); original = model.feats2joints
        features = np.arange(5*263, dtype=np.float32).reshape(1, 5, 263)
        with capture_output(model) as capture:
            expected = model.feats2joints(features)[0, :3].copy()
            np.testing.assert_array_equal(capture.matched(expected), features[0, :3])
            model.feats2joints(features+1)
            with self.assertRaises(ValueError):
                capture.matched(expected)
        self.assertEqual(model.feats2joints, original)
        with self.assertRaises(RuntimeError), capture_output(model):
            raise RuntimeError('upstream failure')
        self.assertEqual(model.feats2joints, original)

    def test_roundtrip_keeps_every_channel_and_cannot_replace_original(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'native.npz'
            f = np.arange(3*263, dtype=np.float32).reshape(3, 263)
            m, s = np.zeros(263, np.float32), np.ones(263, np.float32)
            p = np.zeros((3,22,3), np.float32)
            save_features(path, f, f, p, m, s, 20, {'baseline':'test'})
            with np.load(path, allow_pickle=False) as z:
                np.testing.assert_array_equal(z['normalized_features'], f)
                np.testing.assert_array_equal(z['denormalized_features'], f)
                np.testing.assert_array_equal(z['times_s'], [0,.05,.1])
                self.assertFalse(json.loads(str(z['metadata_json']))['full_anatomical_rotations'])
            with self.assertRaises(FileExistsError):
                save_features(path, f, f, p, m, s, 20, {})
            with self.assertRaises(ValueError):
                save_features(path.with_name('bad.npz'), f[:,:67], f, p, m, s, 20, {})


if __name__ == '__main__':
    unittest.main()
