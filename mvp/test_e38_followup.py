"""Storage isolation, scoped replay and paired physical metrics."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import blackbox_e38_o_workspace as shared
from blackbox_e38_o_spot_verify import physical


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.host=Path(t.name)
        mock=patch.object(shared,'P',self.host)
        mock.start()
        self.addCleanup(mock.stop)
        self.marker=self.host/'.e37-preflight.json'
        self.marker.write_text(json.dumps(dict(candidate=shared.pre.CANDIDATE)))
        self.editor=self.host/'Assets/LightingMvp/Editor/E38AutoLight.cs'
        self.editor.parent.mkdir(parents=True)

    def test_existing_editor_and_lock_protected(self):
        self.editor.write_text('keep')
        with self.assertRaises(RuntimeError), shared.auto_editor():
            self.fail()
        self.assertEqual(self.editor.read_text(),'keep')
        (self.host/'Temp').mkdir()
        (self.host/'Temp/UnityLockfile').touch()
        with self.assertRaises(RuntimeError):
            shared.shared()

    def test_exception_restores_editor(self):
        meta=self.editor.with_suffix('.cs.meta')
        with self.assertRaises(ValueError):
            with shared.auto_editor():
                self.assertTrue(self.editor.is_file())
                meta.write_text('generated')
                raise ValueError('test failure')
        self.assertFalse(self.editor.exists())
        self.assertFalse(meta.exists())

    def test_incompatible_seed(self):
        self.marker.write_text('{"candidate":"other"}')
        with self.assertRaises(RuntimeError):
            shared.shared()


class SpotTests(unittest.TestCase):
    def test_separate_angle_and_color_thresholds(self):
        gt=[.5]*42+[0.,1.,0.,.5,.5]
        case=dict(active=[1],e28Spots=[1],e28Colors=['colored']*7,truth=gt)
        scene=dict(lamps=7,boundsMin=dict.fromkeys('xyz',0.),boundsMax=dict.fromkeys('xyz',1.))
        score=lambda x:physical(case,scene,x)[0]['passed']
        self.assertTrue(score(gt))
        for i,change in [(4,.051),(7,.02),(30,.01),(42,.06),(45,.04),(46,.04)]:
            estimate=gt.copy()
            estimate[i]+=change
            self.assertFalse(score(estimate),i)


if __name__=='__main__':
    unittest.main()
