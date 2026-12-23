# -*- coding: utf-8 -*-
"""AI.py 修复项回归测试（只用标准库）。运行：python3 -m unittest test_bugfix_regressions -v
把 AI.py 放在同目录或 PYTHONPATH 中。"""
import json
import math
import random
import tempfile
import unittest

import AI


def _snap(o, seen=None, out=None, depth=0):
    """收集对象里所有 float（权重快照），用来比较两次构造是否一致。"""
    seen = set() if seen is None else seen
    out = [] if out is None else out
    if id(o) in seen or depth > 10:
        return out
    seen.add(id(o))
    if isinstance(o, float):
        out.append(o)
    elif isinstance(o, (list, tuple)):
        for v in o:
            _snap(v, seen, out, depth + 1)
    elif isinstance(o, dict):
        for v in o.values():
            _snap(v, seen, out, depth + 1)
    elif hasattr(o, "_flat") and hasattr(o, "shape"):
        out.extend(o._flat)
    elif hasattr(o, "__dict__") and not isinstance(o, type):
        for k, v in vars(o).items():
            if k not in ("_rng", "rng"):
                _snap(v, seen, out, depth + 1)
    return out


class TestFixes(unittest.TestCase):

    # --- 101 ---
    def test_pixelcnn_mask_a_hides_center(self):
        self.assertEqual(AI.pixelcnn_mask(3, "A"), [[1, 1, 1], [1, 0, 0], [0, 0, 0]])
        self.assertEqual(AI.pixelcnn_mask(3, "B"), [[1, 1, 1], [1, 1, 0], [0, 0, 0]])

    # --- 104 ---
    def test_sse_event_multiline_framing(self):
        out = AI.sse_event("a\nb\r\nc")
        self.assertEqual(out.count("data: "), 3)
        self.assertNotIn("\r", out)
        self.assertEqual(AI.sse_event("x"), AI.sse_event("x"))
        with self.assertRaises(ValueError):
            AI.sse_event("x", event="a\nb")

    # --- 100 ---
    def test_mota_id_namespaces_independent(self):
        box = [0, 0, 10, 10]
        gt = [{"boxes": [box], "ids": [1]} for _ in range(3)]
        pr = [{"boxes": [box], "ids": [10]} for _ in range(3)]
        r = AI.mota_motp_idf1(gt, pr)
        self.assertEqual(r["idsw"] if "idsw" in r else r.get("IDSW", 0), 0)
        self.assertAlmostEqual(r["mota"] if "mota" in r else r["MOTA"], 1.0)

    # --- 106 ---
    def test_style_transfer_reported_loss_matches_recomputation(self):
        R = random.Random(0)
        c = [[[R.random() for _ in range(6)] for _ in range(6)] for _ in range(3)]
        s = [[[R.random() for _ in range(6)] for _ in range(6)] for _ in range(3)]
        r = AI.style_transfer(c, s, steps=1, lr=1e-9, seed=1,
                              style_weight=1.0, content_weight=0.0)
        fe = r["extractor"]
        ac, as_ = fe.forward(c), fe.forward(s)
        total = 0.0
        for layer in range(len(fe.convs)):
            g, t = AI.gram_matrix(ac[layer]), AI.gram_matrix(as_[layer])
            ch = len(g)
            total += sum((g[i][j] - t[i][j]) ** 2
                         for i in range(ch) for j in range(ch)) / (ch * ch)
        self.assertAlmostEqual(r["style_losses"][0], total, places=9)

    # --- 107 ---
    def test_electra_seed_reproducible(self):
        def mk():
            return AI.ElectraModel(8, d_model=8, num_heads=2, d_ff=8, num_layers=1,
                                   max_len=8, seed=1)
        a, b = mk(), mk()
        self.assertEqual(a.fit([[1, 2, 3, 4, 5]], epochs=2, seed=3),
                         b.fit([[1, 2, 3, 4, 5]], epochs=2, seed=3))

    # --- 108 / 120 ---
    def test_seed_governs_all_init(self):
        cases = {
            "EAGLEDraftHead": lambda: AI.EAGLEDraftHead(8, 10, seed=1),
            "PRMTrainer": lambda: AI.PRMTrainer(4, seed=1),
            "VimClassifier": lambda: AI.VimClassifier(seed=1),
            "iBOTTrainer": lambda: AI.iBOTTrainer(seed=1),
            "MambaBlock": lambda: AI.MambaBlock(8, 4, 4, 2, seed=1),
            "Graphormer": lambda: AI.Graphormer(3, d_model=8, num_heads=2, d_ff=12, seed=2),
            "MambaModel": lambda: AI.MambaModel(8, d_model=8, seed=1) if False else AI.MambaModel(8, seed=1),
            "VQVAE": lambda: AI.VQVAE(8, seed=1),
            "DeepSeekV3Block": lambda: AI.DeepSeekV3Block(8, 2, seed=1),
            "GriffinBlock": lambda: AI.GriffinBlock(8, 2, seed=1),
        }
        for name, f in cases.items():
            with self.subTest(name):
                random.seed(10)
                a = _snap(f())
                random.seed(99)
                b = _snap(f())
                self.assertTrue(a)
                self.assertEqual(a, b)

    def test_seed_scope_restores_global_state(self):
        random.seed(5)
        before = random.getstate()
        AI.Graphormer(3, d_model=8, num_heads=2, d_ff=12, seed=2)
        self.assertEqual(random.getstate(), before)

    # --- 109 ---
    def test_gaussian_splat_uses_current_params(self):
        R = random.Random(3)
        sp = [[[R.random() for _ in range(3)] for _ in range(8)] for _ in range(8)]
        m = AI.GaussianSplatLite(seed=1)
        m.loss_and_backward(sp)
        m.pos[0][0] += 0.3
        l1 = m.loss_and_backward(sp)
        l1 = l1["loss"] if isinstance(l1, dict) else l1
        m2 = AI.GaussianSplatLite(seed=1)
        m2.pos[0][0] += 0.3
        l2 = m2.loss_and_backward(sp)
        l2 = l2["loss"] if isinstance(l2, dict) else l2
        self.assertAlmostEqual(l1, l2, places=12)

    # --- 110 ---
    def test_paged_kv_cache_multilayer_counts(self):
        c = AI.PagedKVCache(2, 1, 2, block_size=2, max_blocks=8)
        r = c.new_request()
        for t in range(3):
            for layer in range(2):
                c.append(r, layer, [[t, t]], [[t, t]])
        self.assertEqual(c.length(r), 3)
        for layer in range(2):
            self.assertEqual([k[0][0] for k in c.get(r, layer)["key"]], [0, 1, 2])

    def test_generate_paged_two_layers_long(self):
        random.seed(1)
        m = AI.CausalLM(10, d_model=8, num_heads=2, d_ff=12, num_layers=2, max_len=12)
        a = AI.generate_paged(m, [1, 2, 3], max_new_tokens=8, temperature=1.0,
                              top_k=1, block_size=2)
        b = m.generate([1, 2, 3], max_new_tokens=8, temperature=1.0, top_k=1,
                       use_cache=True)
        self.assertEqual(a, b)

    # --- 111 ---
    def test_prefix_cache_load_checks_dims(self):
        a = AI.PrefixCache(2, 4)
        b = AI.PrefixCache(3, 4)
        path = tempfile.mkdtemp() + "/p.json"
        b.save(path)
        with self.assertRaises(ValueError):
            a.load(path)

    # --- 112 ---
    def test_versioned_store_get_returns_copy(self):
        v = AI.VersionedStore()
        v.put("a", {"x": [1, 2]})
        d = v.get("a")
        d["x"].append(9)
        self.assertEqual(v.get("a"), {"x": [1, 2]})
        self.assertTrue(v.verify("a"))

    # --- 113 ---
    def test_probe_trainer_reinfers_classes(self):
        p = AI.ProbeTrainer(epochs=3, seed=1)
        p.fit([[0, 1], [1, 0]], [0, 1])
        self.assertEqual(p.num_classes, 2)
        p.fit([[0, 1], [1, 0], [1, 1]], [0, 1, 2])
        self.assertEqual(p.num_classes, 3)

    # --- 114 ---
    def test_feature_extractor_backward_does_not_mutate_input(self):
        import copy
        R = random.Random(1)
        fe = AI.FeatureExtractor(seed=1)
        img = [[[R.random() for _ in range(6)] for _ in range(6)] for _ in range(3)]
        acts = fe.forward(img)
        W = [[[[R.gauss(0, 1) for _ in range(6)] for _ in range(6)] for _ in pl]
             for pl in acts]
        W0 = copy.deepcopy(W)
        fe.backward({i: W[i] for i in range(len(acts))})
        self.assertEqual(W, W0)

    # --- 115 ---
    def test_projector_layers_not_identical(self):
        m = AI.LlavaProjector(6, 6, hidden=6, seed=1)
        p = list(m.parameters())
        self.assertNotEqual(list(p[0]._flat), list(p[2]._flat))
        b = AI.BlipProjector(6, 6, hidden=6, seed=1)
        q = list(b.parameters())
        self.assertNotEqual(list(q[0]._flat), list(q[2]._flat))

    # --- 116 ---
    def test_registry_rollback_keeps_metrics(self):
        d = tempfile.mkdtemp()
        r = AI.ModelRegistry(d)
        m = AI.Model(AI.MLP([2, 3, 1]), loss_fn="mse", lr=0.01)
        r.register("m", m, metrics={"acc": 0.9})
        r.register("m", m, metrics={"acc": 0.5})
        r.rollback("m", 1)
        self.assertEqual(r.describe("m")[-1]["metrics"], {"acc": 0.9})

    # --- 117 ---
    def test_prepare_index_data_window_validation(self):
        tp = AI.TextProcessor("abcdef")
        with self.assertRaises(ValueError):
            tp.prepare_index_data("abcdef", 0)

    # --- 119 ---
    def test_ibot_train_step_reproducible_without_seed(self):
        R = random.Random(1)
        im = [[[[R.random() for _ in range(8)] for _ in range(8)] for _ in range(2)]]
        a, b = AI.iBOTTrainer(seed=1), AI.iBOTTrainer(seed=1)
        self.assertEqual(a.train_step(im)["loss"], b.train_step(im)["loss"])


if __name__ == "__main__":
    unittest.main()
