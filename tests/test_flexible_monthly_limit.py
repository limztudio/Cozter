"""An exhausted account cannot become another Flexible continuation round."""

import unittest

from Cozter import agent


MONTHLY_LIMIT = (
    "You've hit your monthly spend limit · raise it at "
    "https://claude.ai/settings/usage?from=cc_cli_limit_message · "
    "your session limit resets 1pm (Asia/Seoul)"
)


class FlexibleMonthlyLimitTests(unittest.TestCase):
    def test_explicit_monthly_exhaustion_is_terminal_but_configuration_failure_is_not(self):
        for error in (
            MONTHLY_LIMIT,
            "You have reached the monthly spending limit",
            "Account exceeded monthly spend limit",
            "Monthly spending limit has been exceeded",
            "monthly spend limit reached",
        ):
            with self.subTest(error=error):
                self.assertTrue(agent._account_provider_unavailable(error))
                self.assertTrue(agent._terminal_provider_error(error))
        for error in (
            "failed to configure monthly spend limit",
            "Monthly spending limit configuration failed",
            "Set a monthly spend limit to control account costs",
        ):
            with self.subTest(error=error):
                self.assertFalse(agent._account_provider_unavailable(error))
                self.assertFalse(agent._terminal_provider_error(error))
