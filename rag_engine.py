import uuid
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchAny
from google import genai
from config import logger, GEMINI_API_KEY, ROLE_HIERARCHY

# Initialize Gemini Client if key is available
def get_genai_client():
    if not GEMINI_API_KEY:
        return None
    return genai.Client(api_key=GEMINI_API_KEY)

def init_collection(qdrant_client: QdrantClient, collection_name: str = "secure_docs"):
    """
    Creates the target collection in Qdrant if it doesn't already exist.
    """
    logger.info(f"Initializing Qdrant collection: {collection_name}")
    qdrant_client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=3072, distance=Distance.COSINE)
    )

def get_visible_roles(user_role: str) -> list:
    """
    Returns a list of roles that the given user_role is authorized to view.
    e.g., 'Manager' can see ['Guest', 'Analyst', 'Manager']
    """
    roles_order = ["Guest", "Analyst", "Manager", "Admin"]
    if user_role not in roles_order:
        return ["Guest"]
    user_index = roles_order.index(user_role)
    return roles_order[:user_index + 1]

def get_embedding(text: str) -> list:
    """
    Generates a 3072-dimensional vector embedding using Gemini gemini-embedding-001.
    """
    client = get_genai_client()
    if not client:
        logger.warning("Gemini Client not initialized. Returning dummy zero-vector.")
        return [0.0] * 3072

    try:
        response = client.models.embed_content(
            model="models/gemini-embedding-001",
            contents=text
        )
        return response.embeddings[0].values
    except Exception as e:
        logger.error(f"Error generating embedding: {e}")
        return [0.0] * 3072

def parse_pdf_to_chunks(pdf_path: str, doc_name: str, min_role: str) -> list:
    """
    Parses a PDF file. Extracts raw text from each page, then queries Gemini
    to re-structure the raw layout text into clean markdown chunks.
    """
    logger.info(f"Ingesting PDF: {doc_name} with required clearance: {min_role}")
    reader = PdfReader(pdf_path)
    chunks = []
    
    client = get_genai_client()

    for idx, page in enumerate(reader.pages, 1):
        raw_text = page.extract_text()
        if not raw_text.strip():
            continue

        clean_text = raw_text
        
        # If API key is available, use Gemini as a layout-aware semantic parser
        if client:
            prompt = f"""
You are an expert document parser. Re-structure the following text extracted from a PDF page (Page {idx}) into clean, readable semantic markdown.
Re-organize any tables, lists, or headers cleanly. Retain all numbers, values, code structures, and technical specifications exactly.

RAW TEXT:
{raw_text}
"""
            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt
                )
                clean_text = response.text
            except Exception as e:
                logger.warning(f"Failed semantic parsing on page {idx}: {e}. Falling back to raw text.")

        chunks.append({
            "text": clean_text,
            "page_num": idx,
            "doc_name": doc_name,
            "min_role": min_role
        })

    return chunks

def index_chunks(qdrant_client: QdrantClient, chunks: list, collection_name: str = "secure_docs"):
    """
    Generates vector embeddings for each document chunk and inserts them into Qdrant.
    """
    points = []
    for chunk in chunks:
        vector = get_embedding(chunk["text"])
        point_id = str(uuid.uuid4())
        
        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "text": chunk["text"],
                    "page_num": chunk["page_num"],
                    "doc_name": chunk["doc_name"],
                    "min_role": chunk["min_role"]
                }
            )
        )

    if points:
        qdrant_client.upsert(
            collection_name=collection_name,
            points=points
        )
        logger.info(f"Indexed {len(points)} points into Qdrant collection: {collection_name}")


def search_and_synthesize(qdrant_client: QdrantClient, query_text: str, user_role: str, collection_name: str = "secure_docs") -> dict:
    """
    1. Embeds query.
    2. Performs similarity search in Qdrant applying RBAC MatchAny filter.
    3. Synthesizes a response using Gemini based on retrieved context.
    """
    logger.info(f"Processing query '{query_text}' for user with role '{user_role}'")
    query_vector = get_embedding(query_text)
    
    # Define payload query filter: match only chunks with min_role in get_visible_roles(user_role)
    visible_roles = get_visible_roles(user_role)
    rbac_filter = Filter(
        must=[
            FieldCondition(
                key="min_role",
                match=MatchAny(any=visible_roles)
            )
        ]
    )

    # Search Qdrant using the modern query_points API
    results_resp = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=rbac_filter,
        limit=3
    )
    results = results_resp.points

    if not results:
        return {
            "answer": "Access Denied or No Context Found. You do not have permission to view documents matching this query, or no relevant documents exist.",
            "sources": []
        }

    # Extract source contents
    context_blocks = []
    sources = []
    for res in results:
        payload = res.payload
        context_blocks.append(
            f"Source: {payload['doc_name']} (Page {payload['page_num']})\nClearance: {payload['min_role']}\nContent:\n{payload['text']}"
        )
        sources.append({
            "doc_name": payload["doc_name"],
            "page_num": payload["page_num"],
            "min_role": payload["min_role"],
            "score": res.score
        })

    context = "\n\n---\n\n".join(context_blocks)
    client = get_genai_client()
    
    if not client:
        return {
            "answer": "Offline Mode: Retrieved matching documents successfully, but LLM synthesis was skipped because GEMINI_API_KEY is missing.",
            "sources": sources
        }

    prompt = f"""
You are an enterprise AI assistant. Answer the user's query using ONLY the provided verified document contexts. 
If the context does not contain the answer, say "I cannot find the answer in the provided documents."
Always respect user privacy and do not hallucinate information.

USER QUERY:
{query_text}

VERIFIED CONTEXTS:
{context}
"""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return {
            "answer": response.text,
            "sources": sources
        }
    except Exception as e:
        logger.error(f"Error during response synthesis: {e}")
        return {
            "answer": f"Error synthesizing response: {e}",
            "sources": sources
        }
