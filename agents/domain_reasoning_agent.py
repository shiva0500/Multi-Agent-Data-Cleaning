# agents/domain_reasoning_agent.py
from .base_agent import BaseAgent

class DomainReasoningAgent(BaseAgent):
    def __init__(self, rag, shared_context):
        super().__init__("DomainReasoningAgent", rag, shared_context)

        # Define keyword sets for fast domain detection
        self.domain_keywords = {
            "finance": {"transaction","amount","merchant","card","account","balance","salary","cost"},
            "healthcare": {"patient","diagnosis","doctor","disease","icd","dob"},
            "ecommerce": {"product","sku","order","price","review","inventory","stock"}
        }

    def infer_domain(self, columns):
        """
        Infer domain based on presence of keywords in column names
        """
        cols_lower = set(c.lower() for c in columns)
        for domain, keywords in self.domain_keywords.items():
            if cols_lower & keywords:
                return domain
        return "general"

    def act(self):
        cols = list(self.ctx["df"].columns)
        domain = self.infer_domain(cols)
        self.ctx["domain"] = domain
        self._log(f"Inferred domain: {domain}")
        return {"domain": domain}
