"""Optional, thin adapters that produce (retrieve_fn, generate_fn) pairs for
`ragdx.capture` from popular RAG frameworks.

Each adapter is imported lazily and raises a clear ImportError if the framework
isn't installed. They are conveniences only — the generic
`capture_traces(cases, retrieve_fn, generate_fn)` path is the real interface.
"""
