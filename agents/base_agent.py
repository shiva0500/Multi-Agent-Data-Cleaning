# agents/base_agent.py
import time

class BaseAgent:
    """
    Base class for all agents.
    Provides:
    - Shared context access
    - Logging
    - RAG-based reasoning
    """

    def __init__(self, name, rag, shared_context):
        self.name = name
        self.rag = rag
        self.ctx = shared_context

    def _log(self, message):
        entry = {
            "agent": self.name,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "message": message
        }
        self.ctx.setdefault("agent_logs", []).append(entry)

    def reason(self, query, rule_type=None, top_k=2):
        rules = self.rag.retrieve(query, rule_type=rule_type, top_k=top_k)
        self._log(f"RAG query='{query}' type='{rule_type}' → {len(rules)} rules")
        return rules

    def act(self):
        raise NotImplementedError("Each agent must implement act()")
