"""Diagnose a LangChain RAG pipeline with ragdx.

This is a wiring stub — LangChain may not be installed. Uncomment and plug in
your own vector store / chain. ragdx only calls the retriever and chain you pass.
Install: pip install langchain langchain-core
"""

# from langchain_community.vectorstores import FAISS
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# from langchain_core.prompts import ChatPromptTemplate
#
# from ragdx.integrations.langchain import from_langchain
# from ragdx.capture import capture_and_diagnose
# from ragdx.pipeline import summarize
# from ragdx.report import print_report
#
# # 1. Your existing LangChain objects:
# vectorstore = FAISS.load_local("my_index", OpenAIEmbeddings())
# retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
# prompt = ChatPromptTemplate.from_template(
#     "Answer using only this context:\n{context}\n\nQuestion: {question}"
# )
# chain = prompt | ChatOpenAI(model="gpt-4o-mini")   # anything with .invoke
#
# # 2. Adapt them to ragdx's (retrieve_fn, generate_fn) shape:
# retrieve_fn, generate_fn = from_langchain(retriever, chain)
#
# # 3. Capture traces from your test cases and diagnose them:
# cases = [{"question": "...", "expected_answer": "..."}]
# results = capture_and_diagnose(cases, retrieve_fn, generate_fn, k=5)
# print_report(results, summarize(results))
