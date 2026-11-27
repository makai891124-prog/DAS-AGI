import os
import unittest
from unittest.mock import patch

from das_agi.llm_bridge import LLMConfig


class CredentialTests(unittest.TestCase):
    def test_environment_credential_is_not_in_diagnostics(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "example for this test only"}):
            config = LLMConfig.load()
        self.assertTrue(config.is_configured)
        self.assertEqual(config.api_key, "example for this test only")
        self.assertNotIn(config.api_key, repr(config))

    def test_loading_without_credentials_does_not_read_local_files(self):
        with patch.dict(os.environ, {}, clear=True), patch(
            "builtins.open", side_effect=AssertionError("unexpected configuration read")
        ):
            self.assertFalse(LLMConfig.load().is_configured)
