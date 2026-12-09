from newragpipeline import utils

import os

from llama_index.core import SimpleDirectoryReader
from llama_index.core import Document

from llama_index.core import VectorStoreIndex, Settings
from llama_index.llms.ollama import Ollama

from trulens.core import TruSession

from newragpipeline.utils import get_prebuilt_trulens_recorder
from llama_index.core import set_global_handler
import logging, sys


logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)

set_global_handler("simple")

documents = SimpleDirectoryReader(
    input_files=["D:\\llm\\rag\\eBook-How-to-Build-a-Career-in-AI.pdf"]
).load_data()

print(type(documents), "\n")
print(len(documents), "\n")
print(type(documents[0]))
print(documents[0])
print("--------------------------------\n ")

document = Document(text="\n\n".join([doc.text for doc in documents]))

Settings.llm = Ollama(
    model="llama3.2",
    temperature=0.1,
    context_window=8192,  # default asks for 128K -> 18 GB, too big for the GPU
    request_timeout=300,
)
Settings.embed_model = "local:BAAI/bge-small-en-v1.5"

index = VectorStoreIndex.from_documents([document])

# chunk ID → vector
embeddings = index.vector_store.data.embedding_dict
# chunk ID → chunk (text + metadata)
nodes = index.docstore.docs

print(f"Total chunks: {len(embeddings)}")
print(f"Vector size: {len(next(iter(embeddings.values())))}\n")   # 384 for bge-small

for node_id, vector in embeddings.items():
    node = nodes[node_id]
    print("ID:     ", node_id)
    print("Text:   ", node.get_content()[:150].replace("\n", " "), "...")
    print("Vector: ", [round(v, 4) for v in vector[:8]], "...")
    print("-" * 60)

query_engine = index.as_query_engine()
response = query_engine.query(
    "What are steps to take when finding projects to build your experience?"
)

print("\n\nResponse:\n")
print(str(response))

print("\n\nSource Nodes:\n")

for node in response.source_nodes:
    print(node.score, node.text[:200])

eval_questions = []
print("\n\nEvaluation Questions:\n")

with open('D:\\llm\\rag\\eval_questions.txt', 'r') as file:
    for line in file:
        # Remove newline character and convert to integer
        item = line.strip()
        if not item:  # skip blank lines
            continue
        print(item)
        eval_questions.append(item)

new_question = "What is the right AI job for me?"
eval_questions.append(new_question)

print(eval_questions)
tru = TruSession()
tru.reset_database()

tru_recorder = get_prebuilt_trulens_recorder(query_engine,
                                             app_id="Direct Query Engine")

with tru_recorder as recording:
    for question in eval_questions:
        response = query_engine.query(question)


records, feedback = tru.get_records_and_feedback(app_ids=[])

print(records.head())

# launches on http://localhost:8501/
tru.run_dashboard(port=8501)
input("Dashboard running at http://localhost:8501 - press Enter to stop...\n")
tru.stop_dashboard()