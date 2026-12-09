import os

import numpy as np
from dotenv import load_dotenv

load_dotenv()


def get_openai_api_key():
    return os.getenv("OPENAI_API_KEY")


OLLAMA_URL = "http://localhost:11434"


def get_prebuilt_trulens_recorder(
    query_engine, app_id, app_version="v1", grader_model="llama3.2"
):
    """Wrap a LlamaIndex query engine in a TruLens recorder with the RAG triad.

    The RAG triad:
      - Answer Relevance:  is the answer relevant to the question?
      - Context Relevance: is each retrieved chunk relevant to the question?
      - Groundedness:      is the answer supported by the retrieved chunks?
    """
    from trulens.apps.llamaindex import TruLlama
    from trulens.core import Feedback
    from trulens.providers.litellm import LiteLLM

    # The LLM that grades the answers: a local Ollama model, via LiteLLM.
    provider = LiteLLM(
        model_engine=f"ollama/{grader_model}",
        api_base=OLLAMA_URL,
    )

    answer_relevance = Feedback(
        provider.relevance_with_cot_reasons, name="Answer Relevance"
    ).on_input_output()

    context_relevance = (
        Feedback(provider.context_relevance_with_cot_reasons, name="Context Relevance")
        .on_input()
        .on_context(collect_list=False)  # score each chunk separately...
        .aggregate(np.mean)  # ...then average
    )

    groundedness = (
        Feedback(provider.groundedness_measure_with_cot_reasons, name="Groundedness")
        .on_context(collect_list=True)  # all chunks together as the source
        .on_output()
    )

    return TruLlama(
        query_engine,
        app_name=app_id,
        app_version=app_version,
        feedbacks=[answer_relevance, context_relevance, groundedness],
    )
