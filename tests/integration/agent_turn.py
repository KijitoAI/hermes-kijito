"""Runs ONE real Hermes agent turn in this process (the AIAgent loop the CLI and every gateway use),
against a scripted loopback model. Called by test_hermes_e2e.py in a child process whose
HERMES_HOME is the test's home. argv[1] is a JSON spec; prints a JSON result line."""

import json
import sys

spec = json.loads(sys.argv[1])

from run_agent import AIAgent  # noqa: E402

agent = AIAgent(provider="custom", base_url=spec["llm"], api_key="sk-fake", model="fake-model",
                session_id=spec["session_id"], quiet_mode=True, skip_memory=False, **spec.get("agent", {}))
try:
    result = agent.run_conversation(spec["prompt"], conversation_history=[], task_id="t",
                                    turn_author=spec.get("turn_author"))
finally:
    agent.close()
print("RESULT " + json.dumps({"final": result.get("final_response"), "completed": result.get("completed")}))
