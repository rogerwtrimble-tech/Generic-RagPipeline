"""
llm_summary_helper.py
Helper for summarizing document chunks using an LLM.
"""

# You can swap this out with OpenAI, Gemini, or any LLM client you use
# For demonstration, we just join the text and return a truncated version.

def summarize_documents(doc_chunks, query_text=None, max_chars=1000):
    """
    Summarize a list of document chunks into a concise summary.
    
    Args:
        doc_chunks (list[str]): Text chunks retrieved from ChromaDB.
        query_text (str, optional): The user query, can guide summarization.
        max_chars (int): Maximum number of characters in the summary.
        
    Returns:
        str: Concise summary text.
    """
    if not doc_chunks:
        return "No document chunks available for summarization."

    combined_text = " ".join(doc_chunks)
    
    # Truncate for demo purposes
    summary = combined_text[:max_chars] + ("..." if len(combined_text) > max_chars else "")
    
    # In practice, replace the above with a call to your LLM:
    # e.g., response = llm.generate(prompt=f"Summarize: {combined_text}")
    
    return summary
