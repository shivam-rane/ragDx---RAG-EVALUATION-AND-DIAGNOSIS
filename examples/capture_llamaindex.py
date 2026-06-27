"""Diagnose a LlamaIndex RAG pipeline with ragdx.

This is a wiring stub — LlamaIndex may not be installed. Uncomment and plug in
your own index. ragdx only calls the query engine you pass; it does not own it.
Install: pip install llama-index
"""

# from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
#
# from ragdx.integrations.llamaindex import from_llamaindex
# from ragdx.capture import capture_and_diagnose
# from ragdx.pipeline import summarize
# from ragdx.report import print_report
#
# # 1. Your existing LlamaIndex query engine:
# documents = SimpleDirectoryReader("my_docs").load_data()
# index = VectorStoreIndex.from_documents(documents)
# query_engine = index.as_query_engine(similarity_top_k=5)
#
# # 2. Adapt it to ragdx's (retrieve_fn, generate_fn) shape:
# retrieve_fn, generate_fn = from_llamaindex(query_engine)
#
# # 3. Capture traces from your test cases and diagnose them:
# cases = [{"question": "...", "expected_answer": "..."}]
# results = capture_and_diagnose(cases, retrieve_fn, generate_fn, k=5)
# print_report(results, summarize(results))
