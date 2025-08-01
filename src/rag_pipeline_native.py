#!/usr/bin/env python3
"""
Native RAG Pipeline for Llama-2 with Quality Validation

This module provides a RAG pipeline using native Hugging Face transformers
for Llama-2 models, bypassing OpenVINO conversion issues entirely.
"""

import json
import torch
import faiss
from pathlib import Path
from typing import Generator, List, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.panel import Panel

from .quality_validator import QualityValidator, QualityMetrics

console = Console()

class RAGEngineNative:
    """Native RAG Engine using Hugging Face transformers for Llama-2"""
    
    def __init__(self, model_path: str, vector_store_path: str, device: str = "AUTO"):
        """Initialize the native RAG engine"""
        self.model_path = Path(model_path)
        self.vector_store_path = Path(vector_store_path)
        self.device = device
        
        # Initialize quality validator
        self.quality_validator = QualityValidator()
        
        # Load components
        self._load_model()
        self._load_vector_store()
        
        console.print("✅ Native RAG Engine initialized successfully", style="green")
    
    def _load_model(self):
        """Load Llama-2 model and tokenizer"""
        console.print(f"Loading model from: {self.model_path}", style="blue")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
            
            console.print("✅ Model loaded successfully", style="green")
            
        except Exception as e:
            console.print(f"❌ Error loading model: {e}", style="red")
            raise
    
    def _load_vector_store(self):
        """Load FAISS vector store and metadata"""
        try:
            # Load FAISS index
            index_path = self.vector_store_path / "index.faiss"
            if not index_path.exists():
                raise FileNotFoundError(f"FAISS index not found: {index_path}")
            
            self.index = faiss.read_index(str(index_path))
            
            # Load documents metadata
            documents_path = self.vector_store_path / "documents.json"
            if not documents_path.exists():
                raise FileNotFoundError(f"Documents metadata not found: {documents_path}")
            
            with open(documents_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            
            console.print(f"✅ Vector store loaded with {len(self.metadata)} chunks", style="green")
            
        except Exception as e:
            console.print(f"❌ Error loading vector store: {e}", style="red")
            raise
    
    def _create_prompt(self, query: str, context: str) -> str:
        """Create prompt with context for Llama-2"""
        prompt = f"<s>[INST] Based on the following context, answer the question.\n\nContext:\n{context}\n\nQuestion: {query} [/INST]"
        return prompt
    
    def _generate_response_native(self, prompt: str, max_new_tokens: int = 512, 
                                temperature: float = 0.7, do_sample: bool = True) -> str:
        """Generate response using native transformers"""
        try:
            # Tokenize input - don't truncate for RAG prompts
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=False)
            
            # Move inputs to same device as model
            device = next(self.model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    top_p=0.9,
                    top_k=50
                )
            
            # Decode the full generated text
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the new generated text (remove the prompt)
            # The model often regenerates the prompt, so we need to extract only the new content
            if "[/INST]" in generated_text:
                # Extract everything after the last [/INST] marker
                response = generated_text.split("[/INST]")[-1].strip()
            else:
                # Fallback: try to find the prompt and remove it
                prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
                response_tokens = outputs[0][len(prompt_tokens):]
                response = self.tokenizer.decode(response_tokens, skip_special_tokens=True).strip()
                
                # If still contains prompt markers, try to clean it up
                if "[INST]" in response:
                    response = response.split("[INST]")[-1].strip()
            
            return response
            
        except Exception as e:
            console.print(f"❌ Error generating response: {e}", style="red")
            return f"Error generating response: {e}"
    
    def _retrieve_context(self, query: str, k: int = 5) -> str:
        """Retrieve relevant context from vector store"""
        try:
            # Use sentence transformers for embedding
            embedder = SentenceTransformer('all-MiniLM-L6-v2')
            query_embedding = embedder.encode([query])
            
            # Search for similar documents
            distances, indices = self.index.search(query_embedding, k)
            
            # Build context from retrieved documents
            context_chunks = []
            for idx in indices[0]:
                if idx < len(self.metadata):
                    chunk = self.metadata[idx].get('text', '')
                    if chunk:
                        context_chunks.append(chunk)
            
            context = "\n\n".join(context_chunks)
            return context
            
        except Exception as e:
            console.print(f"❌ Error retrieving context: {e}", style="red")
            return ""
    
    def query(self, question: str, k: int = 5, max_new_tokens: int = 512, 
              temperature: float = 0.7, enable_quality_validation: bool = True,
              show_quality_report: bool = False) -> Generator[str, None, None]:
        """Query the RAG system with quality validation"""
        
        console.print(f"Processing query: {question}", style="blue")
        
        # Retrieve context
        context = self._retrieve_context(question, k)
        if not context:
            yield "No relevant context found for your question."
            return
        
        # Create prompt
        prompt = self._create_prompt(question, context)
        
        # Generate initial response
        response = self._generate_response_native(prompt, max_new_tokens, temperature)
        
        # Quality validation and filtering
        if enable_quality_validation:
            filtered_response, is_acceptable, metrics = self.quality_validator.filter_response(
                response, question, context
            )
            
            # If response is not acceptable, try to improve it
            if not is_acceptable:
                console.print("⚠️ Response quality below threshold, attempting improvement...", style="yellow")
                improved_response = self.quality_validator.improve_response(response, metrics)
                
                # Validate improved response
                _, is_improved_acceptable, improved_metrics = self.quality_validator.filter_response(
                    improved_response, question, context
                )
                
                if is_improved_acceptable:
                    response = improved_response
                    metrics = improved_metrics
                else:
                    console.print("⚠️ Could not improve response quality", style="yellow")
            
            # Show quality report if requested
            if show_quality_report:
                self.quality_validator.display_quality_report(metrics, response)
        
        # Yield response in chunks for streaming
        words = response.split()
        chunk_size = 10
        
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            yield chunk + (" " if i + chunk_size < len(words) else "")
    
    def test_generation(self, test_prompts: List[str] = None) -> Dict[str, Any]:
        """Test generation with sample prompts"""
        if test_prompts is None:
            test_prompts = [
                "What is Procyon?",
                "Explain the main features of the system.",
                "How does the benchmark work?"
            ]
        
        results = {}
        
        for prompt in test_prompts:
            console.print(f"\nTesting: {prompt}")
            
            try:
                response = ""
                for chunk in self.query(prompt, enable_quality_validation=True):
                    response += chunk
                
                results[prompt] = {
                    'response': response,
                    'length': len(response),
                    'success': True
                }
                
            except Exception as e:
                results[prompt] = {
                    'error': str(e),
                    'success': False
                }
        
        return results 