# service/rag_service.py
from fastapi import FastAPI, Form, Response
from typing import Optional
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_ollama.chat_models import ChatOllama
from langchain_community.vectorstores import Neo4jVector

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain.chains import GraphCypherQAChain
from langchain_community.graphs import Neo4jGraph
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_experimental.graph_transformers.gliner import GlinerGraphTransformer
from langchain_community.graph_vectorstores.extractors import GLiNERLinkExtractor
from neo4j import GraphDatabase
from langchain.chains import RetrievalQAWithSourcesChain
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from loguru import logger
import yaml
import os
from langsmith import Client as LangSmith


# Initialize embeddings using Ollama for embeddings
ollama_emb = OllamaEmbeddings(model="llama3.2")
llm = ChatOllama(model="llama3.2")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# Prompt template with context
template = """Answer the question based only on the following context:
{context}
Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

# Store session data
session_context = {}
