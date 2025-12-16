# orchestrator.py
import os
import logging
import pandas as pd
import dask.dataframe as dd

from agents.column_type_detector import ColumnTypeDetector
from agents.domain_reasoning_agent import DomainReasoningAgent
from agents.format_agent import FormatStandardisationAgent
from agents.missing_value_agent import MissingValueAgent
from agents.quality_agent import QualityAgent

from rag import RAGRuleRetriever
from rag_rules import RULES

# ---------------- Logging ---------------- #
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/agentic_run.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

# ---------------- Orchestrator ---------------- #
class Orchestrator:
    """
    Central controller for the AI Multi-Agent Data Cleaning system.
    Responsible for:
    - Pipeline selection (Pandas vs Dask)
    - Agent sequencing (fixed: domain → format → missing → quality)
    - Shared context management
    """

    def __init__(self, domain=None, rag_rules=None, size_threshold_mb=50):
        self.domain = domain
        self.size_threshold_mb = size_threshold_mb

        # Prepare RAG rules
        rules = rag_rules if rag_rules is not None else RULES
        if domain:
            rules = sorted(rules, key=lambda r: 0 if r[2] == domain else 1)
            rules = [(r[0], r[1]) for r in rules]
        else:
            rules = [(r[0], r[1]) for r in rules]

        self.rag = RAGRuleRetriever(rules)

        # Shared context
        self.ctx = {
            "df": None,
            "col_types": None,
            "agent_logs": [],
            "metadata": {}
        }

        # ---- Core agents (ONLY 4) ----
        self.domain_agent = DomainReasoningAgent(self.rag, self.ctx)
        self.format_agent = FormatStandardisationAgent(self.rag, self.ctx)
        self.missing_agent = MissingValueAgent(self.rag, self.ctx)
        self.quality_agent = QualityAgent(self.rag, self.ctx)
        self.agents = [
            self.domain_agent,
            self.format_agent,
            self.missing_agent,
            self.quality_agent
        ]

    # ------------------------------------------------ #
    # Decide which pipeline to use based on file size
    # ------------------------------------------------ #
    def _choose_pipeline(self, file_path):
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        pipeline = "dask" if size_mb >= self.size_threshold_mb else "pandas"
        logging.info(f"Pipeline selected: {pipeline} ({size_mb:.2f} MB)")
        return pipeline

    # ------------------------------------------------ #
    # Load CSV into DataFrame (Dask or Pandas)
    # ------------------------------------------------ #
    def _load_dataframe(self, file_path, pipeline):
        if pipeline == "dask":
            df = dd.read_csv(file_path, assume_missing=True)
        else:
            df = pd.read_csv(file_path)
        return df

    # ------------------------------------------------ #
    # Run the orchestrator pipeline
    # ------------------------------------------------ #
    def run(self, file_path):
        logging.info("Starting orchestrator run")

        # 1️⃣ Decide pipeline
        pipeline = self._choose_pipeline(file_path)

        # 2️⃣ Load data
        df = self._load_dataframe(file_path, pipeline)

        # 3️⃣ Convert Dask → Pandas for agent processing
        if pipeline == "dask":
            df = df.compute()

        self.ctx["df"] = df

        # 4️⃣ Detect column types once
        detector = ColumnTypeDetector(df)
        self.ctx["col_types"] = detector.detect_types()

        # 5️⃣ Run agents in fixed order
        for agent in self.agents:
            agent.act()

        # 6️⃣ Prepare results
        result = {
            "pipeline_used": pipeline,
            "rows_final": len(self.ctx["df"]),
            "columns": list(self.ctx["df"].columns),
            "domain": self.ctx.get("domain"),
            "imputation_summary": self.ctx.get("imputation_summary"),
            "quality_report": self.ctx.get("quality_report"),
            "format_applied": self.ctx.get("format_applied"),
            "agent_logs": self.ctx.get("agent_logs")
        }

        logging.info("Orchestrator run completed")
        return result
