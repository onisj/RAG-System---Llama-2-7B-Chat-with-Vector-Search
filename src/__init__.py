"""
RAG System - Retrieval-Augmented Generation with Llama-2

A complete implementation of a Retrieval-Augmented Generation (RAG) system designed
for efficient document querying and intelligent response generation. The system
combines vector search capabilities with large language model inference to provide
accurate, context-aware answers to user queries.

Core Components:
    - document_processor: PDF text extraction and semantic chunking
    - vector_store: FAISS-based vector indexing and similarity search
    - rag_pipeline_native: Native Llama-2 RAG orchestration and inference pipeline
    - quality_validator: Response quality validation and filtering
    - cli: Command-line interface for system interaction

Key Features:
    - Native Hugging Face transformers for reliable Llama-2 inference
    - Vector search with FAISS for fast similarity matching
    - Streaming responses for real-time user interaction
    - Quality validation and response filtering
    - Modular architecture for easy maintenance and extension
    - GPU acceleration support for embeddings and inference
    - Comprehensive error handling and logging

Architecture:
    The system follows a modular design pattern where each component has a specific
    responsibility. The document processor handles text extraction and chunking,
    the vector store manages embeddings and similarity search, and the RAG pipeline
    orchestrates the complete workflow from query to response using native
    Hugging Face transformers.

Usage:
    The system can be used through the command-line interface (rag_cli.py) or
    programmatically by importing the individual components. The CLI provides
    convenient commands for setup, document processing, and querying.

Dependencies:
    - Transformers: For Llama-2 model inference
    - FAISS: For vector similarity search
    - SentenceTransformers: For text embedding generation
    - PyPDF2: For PDF text extraction
    - Rich: For console output and user interface
    - PyTorch: For deep learning operations

Author: Segun Oni
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Segun Oni"
__description__ = "Complete RAG system for Procyon Guide queries" 