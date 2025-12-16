# rag.py
import logging
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np
    FAISS_AVAILABLE = True
except Exception as e:
    FAISS_AVAILABLE = False
    logging.warning("FAISS or sentence-transformers not available. Falling back to simple textual rule matching. Install faiss-cpu and sentence-transformers for full RAG.")

class RAGRuleRetriever:
    def __init__(self, rules, model_name="all-MiniLM-L6-v2"):
        """
        rules: list of (rule_text, rule_type) tuples
        """
        self.rules = rules
        self.rule_texts = [r[0] for r in rules]
        self.rule_types = [r[1] for r in rules]
        if FAISS_AVAILABLE:
            self.model = SentenceTransformer(model_name)
            embeddings = self.model.encode(self.rule_texts, convert_to_numpy=True)
            self.index = faiss.IndexFlatL2(embeddings.shape[1])
            self.index.add(embeddings)
            self.embeddings = embeddings
        else:
            # lightweight fallback: nothing to init
            pass

    def retrieve(self, query, top_k=3, rule_type=None):
        if FAISS_AVAILABLE:
            q_emb = self.model.encode([query], convert_to_numpy=True)
            D, I = self.index.search(q_emb, top_k)
            results = []
            for idx in I[0]:
                if idx < 0: continue
                if rule_type is None or self.rule_types[idx] == rule_type:
                    results.append(self.rules[idx][0])
            return results
        else:
            # fallback: simple keyword score
            q = query.lower()
            scored = []
            for text, rtype in zip(self.rule_texts, self.rule_types):
                if rule_type and rtype != rule_type:
                    continue
                score = sum(1 for token in q.split() if token in text.lower())
                scored.append((score, text))
            scored.sort(reverse=True)
            return [t for s,t in scored[:top_k]]
