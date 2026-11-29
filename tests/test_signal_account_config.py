"""Account routing configuration without network access or native accounts."""
import unittest
from unittest import mock

from Cozter import config
from Cozter.tests.helpers import temporary_config


class SignalAccountConfigTests(unittest.TestCase):
    base = {"signal_group_urls": ["https://signal.group/#fixture"],
            "signal_jsonrpc_socket": "tcp://127.0.0.1:7584"}

    def test_invalid_account_values_are_not_silently_discarded(self):
        for value in (None, True, False, 123, [], {}):
            with self.subTest(value=value), temporary_config({**self.base, "signal_account": value}):
                with mock.patch("builtins.print") as output, self.assertRaises(SystemExit):
                    config.load_config()
                self.assertIn("signal_account", str(output.call_args))

    def test_account_without_group_and_socket_is_rejected(self):
        with temporary_config({"signal_account": "+12025550123"}):
            with mock.patch("builtins.print") as output, self.assertRaises(SystemExit):
                config.load_config()
            self.assertIn("signal_group_urls", str(output.call_args_list))


if __name__ == "__main__":
    unittest.main()
