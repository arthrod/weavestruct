import yaml
from fastapi import APIRouter, FastAPI, HTTPException
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from neo4j import GraphDatabase
from loguru import logger
from prometheus_client import Counter, Histogram

from src.dependencies import get_metrics_manager, get_s3_service, get_neo4j_service
from src.services.neo4j_service import Neo4jService
from src.services.s3_service import S3Service
from src.config import settings

from langchain_community.graphs import Neo4jGraph
from langchain_community.vectorstores.neo4j_vector import Neo4jVector, SearchType
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_ollama.chat_models import ChatOllama
from langchain_core.documents import Document as LCDocument
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import GraphCypherQAChain
from langchain_experimental.graph_transformers.gliner import GlinerGraphTransformer
from langchain_community.graph_vectorstores.extractors import GLiNERLinkExtractor

from langchain_community.vectorstores.utils import maximal_marginal_relevance
import numpy as np


class DocumentInput(BaseModel):
    """Représente un document à indexer."""
    text: str = Field(..., description="Contenu textuel du document")
    metadata: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Méta-données associées au document"
    )

class QueryInput(BaseModel):
    """Représente une requête utilisateur simple."""
    query: str = Field(..., description="La requête de l'utilisateur.")

class CypherQueryInput(BaseModel):
    """Représente une requête utilisateur pour Cypher, avec un schéma en option."""
    query: str = Field(..., description="La question de l'utilisateur.")
    schema: str = Field(default="Your graph schema here", description="Schéma du graphe à inclure dans le prompt.")


app = FastAPI(title="Graph RAG API", version="1.0.0")
router = APIRouter()

# Services et métriques
neo4j_service: Neo4jService = get_neo4j_service()
s3_client: S3Service = get_s3_service()
metrics = get_metrics_manager()

REQUEST_LATENCY = Histogram('request_duration_seconds', 'Time spent processing request')
REQUEST_COUNT = Counter('request_total', 'Total number of requests')

# Connexion Neo4j et graph
driver = neo4j_service.driver
graph = Neo4jGraph(settings.NEO4J_URI, settings.NEO4J_USER, settings.NEO4J_PASSWORD)

# Chargement config GLiNER
with open('conf/gli_config.yml', 'r') as file:
    config = yaml.safe_load(file)

# Embeddings & LLM
ollama_emb = OllamaEmbeddings(model="llama3.2")
llm = ChatOllama(model="llama3.2")

# GLiNER extractor & transformer
gliner_extractor = GLiNERLinkExtractor(
    labels=config["labels"],
    model="urchade/gliner_multi_pii-v1"
)
graph_transformer = GlinerGraphTransformer(
    allowed_nodes=config["allowed_nodes"],
    allowed_relationships=config["allowed_relationships"],
    gliner_model="knowledgator/gliner-multitask-large-v0.5",
    glirel_model="jackboyla/glirel-large-v0",
    entity_confidence_threshold=0.1,
    relationship_confidence_threshold=0.1,
)

# Global vector store variables
VECTOR_STORE = None
INDEX_NAME = "vector"
KEYWORD_INDEX_NAME = "keyword"
SEARCH_TYPE = SearchType.HYBRID
NODE_LABEL = "Chunk"
EMBEDDING_PROPERTY = "embedding"
TEXT_PROPERTY = "text"


def format_docs(docs: List[LCDocument]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


# Prompt de contexte pour chat RAG
context_template = """Answer the question based only on the following context:
{context}
Question: {question}
"""
prompt = ChatPromptTemplate.from_template(context_template)

# Exemples de question->requête Cypher (pour l'aide few-shot)
examples = [
    {
        "question": "Quels travailleurs vivent au Canada et parlent allemand ?",
        "query": "MATCH (p:Personne)-[:HABITE_A]->(:Pays {nom: 'Canada'}), (p)-[:PARLE]->(:Langue {nom: 'Allemand'}) RETURN p.nom",
    },
    {
        "question": "Dans quels pays vivent les travailleurs qui parlent espagnol ?",
        "query": "MATCH (p:Personne)-[:PARLE]->(:Langue {nom: 'Espagnol'})<-[:PARLE]-(travailleur:Personne)-[:HABITE_A]->(c:Pays) RETURN DISTINCT c.nom AS Pays",
    },
    {
        "question": "Dans quelles entreprises travaillent les personnes nommées John ?",
        "query": "MATCH (p:Personne {nom: 'John'})-[:TRAVAILLE_DANS]->(c:Entreprise) RETURN c.nom",
    },
]

# Sélecteur d'exemples sémantiques
example_selector = SemanticSimilarityExampleSelector.from_examples(
    examples=examples,
    embeddings=HuggingFaceEmbeddings(),
    vectorstore_cls=Neo4jVector,
    url=settings.NEO4J_URI,
    username=settings.NEO4J_USER,
    password=settings.NEO4J_PASSWORD,
    k=3,
    input_keys=["question"],
)


@router.post("/initialize_index_from_existing_graph/", tags=["Initialization"])
async def initialize_index_from_existing_graph(
    node_label: str,
    text_node_properties: List[str],
    embedding_node_property: str = "embedding",
    index_name: str = "vector",
    keyword_index_name: str = "keyword",
    search_type: str = "hybrid"
):
    """
    Initialise le vector store à partir d'un graphe Neo4j existant.
    Cette méthode va parcourir les nœuds correspondants au label fourni,
    extraire les textes, calculer leurs embeddings, et créer l'index vectoriel.

    Paramètres:
    - node_label: Le label des nœuds à indexer (ex: "Document")
    - text_node_properties: Liste des propriétés textuelles (ex: ["title", "content"])
    - embedding_node_property: Nom de la propriété où stocker les embeddings (par défaut: "embedding")
    - index_name: Nom de l'index vectoriel (par défaut: "vector")
    - keyword_index_name: Nom de l'index full-text (par défaut: "keyword")
    - search_type: Type de recherche ("vector" ou "hybrid"). Par défaut: "hybrid".

    Assurez-vous que:
    - Le graphe contient des nœuds avec le label spécifié
    - Les propriétés textuelles existent sur ces nœuds
    - Vous avez les droits d'écriture sur la base Neo4j.
    """
    global VECTOR_STORE

    if not text_node_properties:
        raise HTTPException(status_code=400, detail="Must provide at least one text node property.")

    logger.info(
        f"Initializing index from existing graph for label '{node_label}' with text properties {text_node_properties}"
    )

    try:
        VECTOR_STORE = Neo4jVector.from_existing_graph(
            embedding=ollama_emb,
            url=settings.NEO4J_URI,
            username=settings.NEO4J_USER,
            password=settings.NEO4J_PASSWORD,
            node_label=node_label,
            text_node_properties=text_node_properties,
            embedding_node_property=embedding_node_property,
            index_name=index_name,
            keyword_index_name=keyword_index_name,
            search_type=search_type
        )
    except Exception as e:
        logger.error(f"Error initializing from existing graph: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

    logger.info("Index initialized from existing graph successfully.")
    return {"status": "Index initialized from existing graph successfully"}


@router.post("/initialize_index/", tags=["Initialization"], response_description="Index initialized successfully")
async def initialize_index(docs: List[DocumentInput]):
    """
    Initialise le vector store en créant un index vectoriel si nécessaire.

    Il faut fournir un tableau de documents, chacun ayant au minimum un champ "text".
    Optionnellement, un champ "metadata" peut être fourni.
    """
    global VECTOR_STORE
    if not docs:
        raise HTTPException(status_code=400, detail="No documents provided.")

    # Vérification que tous les documents ont un champ text non vide
    for doc in docs:
        if not doc.text or not isinstance(doc.text, str):
            raise HTTPException(status_code=400, detail="All documents must have a non-empty 'text' field.")

    logger.info("Initializing index from provided documents...")
    texts = [d.text for d in docs]
    metadatas = [d.metadata for d in docs]

    VECTOR_STORE = Neo4jVector.from_documents(
        documents=[LCDocument(page_content=t, metadata=m) for t, m in zip(texts, metadatas)],
        embedding=ollama_emb,
        url=settings.NEO4J_URI,
        username=settings.NEO4J_USER,
        password=settings.NEO4J_PASSWORD,
        index_name=INDEX_NAME,
        keyword_index_name=KEYWORD_INDEX_NAME,
        search_type=SEARCH_TYPE,
        node_label=NODE_LABEL,
        embedding_node_property=EMBEDDING_PROPERTY,
        text_node_property=TEXT_PROPERTY,
        pre_delete_collection=False,
    )

    logger.info("Index initialized successfully.")
    return {"status": "Index initialized successfully"}


@router.post("/search/", tags=["Search"], response_description="Hybrid search results")
async def hybrid_search(body: QueryInput, k: int = 4):
    """
    Effectue une recherche hybride (vector + keyword) sur l'index.
    """
    if VECTOR_STORE is None:
        raise HTTPException(
            status_code=400,
            detail="Index not initialized. Please call /initialize_index first."
        )

    query = body.query
    logger.info(f"Performing hybrid search for: {query}")
    docs = VECTOR_STORE.similarity_search(query, k=k)
    results = [{"text": d.page_content, "metadata": d.metadata} for d in docs]
    return {"query": query, "results": results}


@router.post("/mmr_search/", tags=["Search"], response_description="MMR search results")
async def mmr_search(body: QueryInput, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5):
    """
    Recherche MMR (Maximal Marginal Relevance) pour diversifier les résultats.
    """
    if VECTOR_STORE is None:
        raise HTTPException(
            status_code=400,
            detail="Index not initialized. Please call /initialize_index first."
        )

    query = body.query
    logger.info(f"Performing MMR search for: {query}")
    docs_and_scores = VECTOR_STORE.similarity_search_with_score(query, k=fetch_k, params={}, filter=None)
    query_embedding = ollama_emb.embed_query(query)
    doc_embeddings = [d.metadata.get("_embedding_") for d, _ in docs_and_scores]

    filtered = [(d, s, emb) for (d, s), emb in zip(docs_and_scores, doc_embeddings) if emb is not None]
    if not filtered:
        return {"query": query, "results": []}

    docs, scores, embeddings = zip(*filtered)
    mmr_indices = maximal_marginal_relevance(np.array(query_embedding), list(embeddings), lambda_mult=lambda_mult, k=k)
    selected_docs = [docs[i] for i in mmr_indices]

    results = [{"text": d.page_content, "metadata": d.metadata} for d in selected_docs]
    return {"query": query, "results": results}


@router.post("/chat/", tags=["Chat"], response_description="RAG chat response")
async def chat(body: QueryInput):
    """
    Chat RAG: utilise la récupération + LLM pour répondre aux questions.
    """
    if VECTOR_STORE is None:
        raise HTTPException(
            status_code=400,
            detail="Index not initialized. Please call /initialize_index first."
        )

    query = body.query
    logger.info(f"Processing chat query: {query}")
    retriever = VECTOR_STORE.as_retriever()
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    try:
        response = rag_chain.invoke({"question": query})
        return {"query": query, "response": response}
    except Exception as e:
        logger.error(f"Error processing chat query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/cypher_query/", tags=["Cypher"], response_description="Cypher query and results")
async def cypher_query(body: CypherQueryInput):
    """
    Convertit une question en requête Cypher à l'aide d'exemples sélectionnés dynamiquement.
    Fournit également le résultat de la requête exécutée sur Neo4j.
    """
    query = body.query
    schema = body.schema
    logger.info(f"Processing Cypher query: {query}")
    try:
        # Sélection dynamique d'exemples pertinents
        selected_examples = example_selector.select_examples({"question": query})
        
        # Construire la section exemples
        examples_str = ""
        for ex in selected_examples:
            examples_str += f"Entrée utilisateur : {ex['question']}\nRequête Cypher : {ex['query']}\n\n"

        # Prompt final statique
        template_str = (
            "Vous êtes un expert Neo4j. Créez une requête Cypher correcte pour la question donnée.\n\n"
            f"Voici le schéma du graphe\n{{schema}}.\n\n"
            "Exemples de questions et leurs requêtes Cypher correspondantes :\n" +
            examples_str +
            "Entrée utilisateur : {question}\nRequête Cypher : "
        )

        final_prompt = PromptTemplate(
            input_variables=["schema", "question"],
            template=template_str
        )

        # Créer une instance locale de GraphCypherQAChain avec ce prompt
        local_qa_chain = GraphCypherQAChain.from_llm(
            graph=graph,
            cypher_llm=llm,
            qa_llm=llm,
            cypher_prompt=final_prompt,
            verbose=True,
            validate_cypher=True,
            use_function_response=True,
            allow_dangerous_requests=True
        )

        result = local_qa_chain.invoke({"query": query, "schema": schema})
        
        if 'intermediate_steps' in result:
            cypher_query = result['intermediate_steps'][0].get('query', "No Cypher query generated")
            graph_result = result['intermediate_steps'][1].get('context', 'No context available')
        else:
            cypher_query = "No Cypher query generated"
            graph_result = "No graph result available"
        
        final_response = result.get('result', 'No result generated')

        return {
            "query": query,
            "response": final_response,
            "cypher_query": cypher_query,
            "graph_result": graph_result,
        }
    except Exception as e:
        logger.error(f"Error processing Cypher query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


app.include_router(router, prefix="/api", tags=["Graph RAG"])

