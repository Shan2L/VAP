import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vap.server import fabric, settings


class FabricTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "local POSIX model discovery")
    def test_read_weight_metadata_inside_configured_root(self):
        with TemporaryDirectory() as base:
            root = Path(base) / "weights"
            model = root / "org" / "small"
            model.mkdir(parents=True)
            (model / "model.safetensors").touch()
            (model / "config.json").write_text(
                json.dumps({"text_config": {"num_attention_heads": 16}})
            )
            path = Path(base) / "config.json"
            path.write_text(json.dumps({"model_cfg": {"model_path": str(root)}}))
            with (
                patch.object(settings, "CONFIG_PATH", path),
                patch.dict(os.environ, VAP_MODEL_ROOTS=""),
            ):
                args = {"kind": "models", "nodes": [fabric.HEAD]}
                result = fabric.discover(dict(args, root=str(root)))
                self.assertEqual(
                    result[0]["models"], [{"name": "org/small", "heads": 16}]
                )
                self.assertIn("error", fabric.discover(dict(args, root=base))[0])
                for bad in ["/", str(root) + "/..", ""]:
                    with self.assertRaises(ValueError):
                        fabric.discover(dict(args, root=bad))

    def test_nodes_checked_before_any_commands(self):
        with patch.object(fabric, "query") as query:
            for nodes in [[], ["unknown"], ["-bad"], [fabric.HEAD, fabric.HEAD]]:
                with self.assertRaises(ValueError):
                    fabric.discover(dict(nodes=nodes, workers=["-bad"], kind="gpu"))
            query.assert_not_called()
        with self.assertRaises(ValueError):
            fabric.sample(dict(nodes=[fabric.HEAD]))
        with patch.object(fabric, "link_pair") as sample:
            fabric.sample(dict(nodes=[fabric.HEAD, "work"], workers=["work"]))
            sample.assert_called_once_with(fabric.HEAD, "work", None)
