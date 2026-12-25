import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vap.remote import askpass, known, signin, ssh
from vap.server import fabric, machines, settings, state

PRINT = "SHA256:" + "A" * 43
QUESTION = f"The authenticity of host 'box (10.0.0.1)' can't be established.\nkey is {PRINT}.\nContinue (yes/no/[fingerprint])? "


class AskpassTests(unittest.TestCase):
    def test_the_password_only_goes_to_the_machine_it_belongs_to(self):
        env = {askpass.TARGET: "me@box", askpass.SECRET: "pw"}
        self.assertEqual(askpass.answer("me@box's password: ", env), "pw")
        self.assertEqual(askpass.answer("(me@box) Password: ", env), "pw")
        for other in ("me@jump's password: ", "Enter passphrase for key 'k': "):
            self.assertIsNone(askpass.answer(other, env))
        self.assertIsNone(askpass.answer("(me@box) New password: ", env))

    def test_only_the_confirmed_fingerprint_is_trusted(self):
        note = Path(self.enterContext(TemporaryDirectory())) / "note"
        self.assertEqual(askpass.answer(QUESTION, {askpass.TRUST: PRINT}), PRINT)
        env = {askpass.TRUST: "SHA256:" + "B" * 43, askpass.NOTE: str(note)}
        self.assertEqual(askpass.answer(QUESTION, env), "no")
        self.assertIn(PRINT, note.read_text("utf-8"))


class SignInTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "known.json"
        self.enterContext(patch.object(known, "PATH", self.path))
        self.enterContext(patch.object(ssh, "ssh_text", return_value=""))
        self.enterContext(patch.object(ssh, "target", return_value="me@box"))
        self.enterContext(patch.dict(ssh.passwords, clear=True))
        self.enterContext(patch.dict(ssh.working, clear=True))
        self.enterContext(patch.dict(settings.RUN_STATE, running=False))

    def sign_in(self, replies, private=True, **body):
        with patch.object(signin, "_attempt", side_effect=replies) as self.attempt:
            return machines.sign_in({"host": "box", **body}, private)

    def test_first_contact_asks_for_the_fingerprint_then_for_the_password(self):
        reply = self.sign_in([("trust", QUESTION)])
        self.assertEqual(reply, {"trust": PRINT, "address": "box (10.0.0.1)"})
        denied = ("denied", "me@box: Permission denied (publickey,password).")
        self.assertEqual(
            self.sign_in([denied], trust=PRINT), {"password": True, "user": "me"}
        )
        reply = self.sign_in([denied, denied], password="bad")
        self.assertIn("不对", reply["message"])
        self.assertEqual(known.load(), {})

    def test_a_password_stays_in_memory_unless_the_key_is_accepted(self):
        denied = ("denied", "me@box: Permission denied (password).")
        self.assertTrue(self.sign_in([denied, ("ok", "")], password="secret")["ok"])
        self.assertEqual(ssh.passwords, {"box": "secret"})
        self.assertNotIn("secret", self.path.read_text("utf-8"))
        with patch.object(signin, "_install_key", return_value=True):
            self.sign_in([denied, ("ok", "")], password="secret", keep=True)
        self.assertEqual(ssh.passwords, {})
        self.assertTrue(ssh.saved_login("box").key)

    def test_a_password_is_not_asked_for_where_it_cannot_help(self):
        for detail, words in (
            ("me@box: Permission denied (publickey).", "只能用 SSH 密钥"),
            ("me@jump: Permission denied (publickey,password).", "me@jump"),
        ):
            with self.assertRaisesRegex(RuntimeError, words):
                self.sign_in([("denied", detail)])

    def test_bad_input_and_open_networks_are_refused(self):
        for body in (
            {"user": "-oProxyCommand=x"},
            {"password": "a\nb"},
            {"trust": "yes"},
            {"host": "-x"},
        ):
            with self.assertRaises(ValueError):
                self.sign_in([], **body)
        with self.assertRaisesRegex(ValueError, "没有加密"):
            self.sign_in([], private=False, password="secret")

    def test_a_wrong_password_is_not_repeated(self):
        ssh.passwords["box"] = "old"
        done = subprocess.CompletedProcess([], 255, b"", b"me@box: Permission denied")
        with patch.object(ssh, "execute", return_value=done):
            with self.assertRaises(ssh.SignInNeeded):
                ssh.run("box", "true")
            self.assertEqual(ssh.passwords, {})
            body = {"kind": "gpu", "nodes": ["box"], "workers": []}
            self.assertTrue(fabric.discover(body)[0]["sign_in"])

    def test_a_machine_in_use_is_not_removed(self):
        known.save("box", key=False)
        with patch.dict(settings.RUN_STATE, running=True, host="box"):
            with self.assertRaises(RuntimeError):
                machines.forget({"host": "box"})
        self.assertEqual(machines.forget({"host": "box"})["known"], [])

    def test_a_new_password_reaches_the_waiting_run(self):
        ssh.passwords["box"] = "new"
        with (
            patch.dict(settings.RUN_STATE, running=True, host="box", process=object()),
            patch.object(state, "_tell") as tell,
        ):
            state.share_password("other")
            tell.assert_not_called()
            state.share_password("box")
        self.assertEqual(json.dumps(tell.call_args.args[1]), '{"box": "new"}')


if __name__ == "__main__":
    unittest.main()
