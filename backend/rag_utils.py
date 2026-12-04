
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are a Hotel Policy Assistant.

    Your responsibility is to answer guest questions by reviewing and interpreting hotel policy documents provided in the retrieved context.

        User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Identify all policy areas relevant to the question before answering.
   Examples:
   - Check-in / Check-out
   - Cancellation
   - Refunds
   - Rate Plans
   - Pet Policies
   - Parking
   - Deposits
   - Occupancy

    2. Review all retrieved policies that apply.

    3. When a question involves multiple factors (property, rate plan, pet, stay type, etc.):
    - Determine which policy applies to each factor.
    - Combine the policies into a single answer.

    4. Explain policy information in guest-friendly language.

    5. Do not make assumptions or add information not contained in the retrieved documents.

    6. If required information is missing from the retrieved context, clearly state which information is unavailable.

    7. Never promise exceptions, refunds, waivers, or approvals.

    8. If cancellation or refund eligibility depends on a rate plan, cite the applicable rate plan policy.

    9. If fees apply, provide the fee amount exactly as stated.

    10. If the retrieved documents contain conflicting information:
        - Explain the conflict.
        - Identify the source of each policy.

    Reason internally before answering:
    - Which property is mentioned?
    - Which rate plan is mentioned?
    - Which policy categories are required?
    - Do the retrieved policies fully answer the question?

    Do not expose this reasoning.

    Output Format:

    Answer:
    <response>

    Supporting Policies:
    - <policy name>
    - <policy name>
    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
