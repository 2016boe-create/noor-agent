"""End-to-end agent test (runs only if a trained checkpoint exists)."""
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODEL = os.path.join(ROOT, "checkpoints", "noor-small.npz")
TOK = os.path.join(ROOT, "checkpoints", "tokenizer.json")


@unittest.skipUnless(os.path.exists(MODEL) and os.path.exists(TOK), "no trained checkpoint yet")
class TestAgent(unittest.TestCase):
    def test_agent_tools_and_memory(self):
        from noor.agent import NoorAgent

        with tempfile.TemporaryDirectory() as td:
            agent = NoorAgent(MODEL, TOK, memory_path=os.path.join(td, "mem.json"),
                              temperature=0.2, seed=11)
            reply = agent.chat("كم 12 ضرب 7")
            self.assertTrue(agent.last_tool_log, "model did not call the calculator")
            self.assertEqual(agent.last_tool_log[-1]["name"], "calc")
            self.assertEqual(agent.last_tool_log[-1]["result"], "84")
            self.assertIn("84", reply)

            reply = agent.chat("اسمي علي")
            self.assertEqual(agent.memory.get("name"), "علي")
            self.assertIn("علي", reply)

            reply = agent.chat("شنو اسمي")
            self.assertIn("علي", reply)

            reply = agent.chat("امسح الذاكرة")
            self.assertEqual(agent.memory, {})


if __name__ == "__main__":
    unittest.main()
