import pytest

from ticket_intel.llm import LLMAssistant
from ticket_intel.pipeline import DEFAULT_ARTIFACTS, TicketIntelligence


@pytest.fixture(scope="session")
def engine():
    if not DEFAULT_ARTIFACTS.exists():
        from ticket_intel.train import main
        main(["--no-figures"])
    llm = LLMAssistant(api_key=None)
    llm.client = None  # tests never call the network
    return TicketIntelligence.load(DEFAULT_ARTIFACTS, llm=llm)
