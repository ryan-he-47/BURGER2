"""Fast checks of request, layout, label and export contracts. No physics rollouts."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rig import DEFAULTS
from tasks import condition, json_lines, read_json
from batch import BASE, execute, parse_request
from policy import labels_for, state
from language import assemble
from pickup import pickup_key
from build import score


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.request = dict(category="worm",asset="bottle",size="large",position="upper left",
                            svg="motifs/worm.svg")
        self.context = TemporaryDirectory()
        self.addCleanup(self.context.cleanup)
        self.tmp = Path(self.context.name)

    def test_missing_layout_or_unknown_or_injected_input(self):
        for key in ("position","size"):
            r=self.request.copy()
            del r[key]
            with self.assertRaises(ValueError):
                parse_request(r,BASE)
        for update in ({"size":""},{"position":"left"},{"asset":"unknown"},{"mode":"hold"},
                       {"source_id":"1234"},{"source_id":123},{"category":"not a category"}):
            with self.assertRaises(ValueError):
                parse_request({**self.request,**update},BASE)

    def test_svg_id_and_orientation(self):
        spec,src=parse_request(self.request,BASE)
        self.assertEqual(src["origin"],"manifest-svg")
        self.assertEqual(len(src["xy"]),6)
        self.assertTrue(src["y_down"])
        self.assertEqual(spec["position"],"upper left")
        self.assertEqual(spec["size"],"large")

    def test_invalid_requests_do_not_create_positives(self):
        path=self.tmp/"manifest.jsonl"
        path.write_text("[]\nnull\nnot-json\n{}\n",encoding="utf8")
        folder=self.tmp/"bad"
        rows=execute(path,folder)
        self.assertEqual([r["status"] for r in rows],["invalid"]*4)
        self.assertFalse((folder/"language/labels.jsonl").exists())
        path.write_text("{}\n",encoding="utf8")
        with self.assertRaises(ValueError):
            execute(path,folder)

    def test_only_failed_episodes_still_get_rejection_records(self):
        json_lines(self.tmp/"tasks.jsonl",[dict(id="miss",mode="track",accepted=False,failed=["layout"])])
        assemble(self.tmp,free=self.tmp/"rewrites.jsonl")
        dest=self.tmp/"language"
        self.assertEqual(read_json(dest/"stats.json")["accepted"],0)
        self.assertEqual((dest/"labels.jsonl").read_bytes(),b"")
        self.assertIn("miss",(dest/"rejected.jsonl").read_text(encoding="utf8"))

    def test_same_intent_different_sources_one_caption(self):
        base=dict(asset="bottle",category="fish",size="large",position="center",
                  frame="upright_patch_v1",mode="track",accepted=True)
        rows=[dict(**base,id="a",source_id="11"),dict(**base,id="b",source_id="22")]
        rows.extend([{**rows[0],"mode":"hold","id":"h"},
                     {**rows[1],"id":"f","accepted":False}])
        json_lines(self.tmp/"tasks.jsonl",rows)
        assemble(self.tmp,free=self.tmp/"rewrites.jsonl")
        labels=self.tmp/"language/labels.jsonl"
        result=labels_for(rows[:2],labels)
        self.assertEqual([r["source_id"] for r in result],["11","22"])
        self.assertEqual(result[0]["text"],result[1]["text"])
        stats=read_json(self.tmp/"language/stats.json")
        self.assertEqual((stats["primary_labels"],stats["control_labels"],stats["rejected"]),(24,12,1))
        self.assertEqual(stats["conflicts"],0)
        with self.assertRaises((ValueError,KeyError)):
            labels_for([{**rows[0],"asset":"ycb_apple"}],labels)

    def test_layout_distinguishes_translation_and_scale(self):
        patch=type("Patch",(),dict(span=.036))()
        spec=condition("bottle","fish","medium","center")
        uv=np.array([[-.0072,0],[.0072,0]])
        self.assertTrue(score(uv,patch,spec)["clean_layout"])
        self.assertFalse(score(uv+.001,patch,spec)["clean_layout"])
        self.assertFalse(score(uv*1.1,patch,spec)["clean_layout"])
        self.assertFalse(score(uv[:0],patch,spec)["clean_layout"])

    def test_policy_state_cannot_use_free_body(self):
        q=np.tile(np.arange(24,dtype=float),(75,1))
        first=state(dict(qpos=q))
        q[:,17:]=1e9
        np.testing.assert_array_equal(first,state(dict(qpos=q)))
        self.assertEqual(first.shape,(3,17))
        self.assertEqual(first[0].tolist(),[*range(7),*range(8,17),7])

    def test_different_grasps_do_not_share_camera_prefix(self):
        row=dict(asset="bottle",cfg=asdict(DEFAULTS["bottle"]))
        other=dict(asset="bottle",cfg={**row["cfg"],"grip_x":.04})
        self.assertNotEqual(pickup_key(row),pickup_key(other))


if __name__=="__main__":
    folder=BASE.parent/"labels/offline/tests"
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(Pipeline),
              unittest.defaultTestLoader.discover(str(folder),pattern="test_*.py")])
    raise SystemExit(0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1)
