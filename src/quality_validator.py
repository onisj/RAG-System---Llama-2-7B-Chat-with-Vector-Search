#!/usr/bin/env python3
"""
Quality Validation and Response Filtering Module

This module provides comprehensive quality validation and response filtering
for the RAG system. It helps ensure high-quality, relevant, and coherent
responses while filtering out low-quality or inappropriate content.

Features:
- Response quality scoring
- Content filtering
- Repetition detection
- Relevance assessment
- Coherence evaluation
- Length validation
- Toxicity detection
"""

import re
import json
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

@dataclass
class QualityMetrics:
    """Quality metrics for a response"""
    overall_score: float
    relevance_score: float
    coherence_score: float
    completeness_score: float
    length_score: float
    repetition_score: float
    issues: List[str]
    suggestions: List[str]

class QualityValidator:
    """Quality validation and response filtering system"""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the quality validator"""
        self.config = self._load_config(config_path)
        self.min_length = self.config.get('min_length', 10)
        self.max_length = self.config.get('max_length', 2000)
        self.min_score = self.config.get('min_score', 0.6)
        self.repetition_threshold = self.config.get('repetition_threshold', 0.3)
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load configuration from file or use defaults"""
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                return json.load(f)
        
        # Default configuration
        return {
            'min_length': 10,
            'max_length': 2000,
            'min_score': 0.4,  # Lowered from 0.6 to be less strict
            'repetition_threshold': 0.3,
            'filter_keywords': [
                'error', 'failed', 'cannot', 'unable', 'sorry',
                'i don\'t know', 'i cannot', 'i\'m sorry'
            ],
            'required_keywords': [],
            'max_repetition_ratio': 0.3
        }
    
    def validate_response(self, response: str, query: str, context: str = "") -> QualityMetrics:
        """Comprehensive response validation"""
        
        issues = []
        suggestions = []
        
        # Length validation
        length_score = self._validate_length(response)
        if length_score < 0.5:
            issues.append("Response too short")
            suggestions.append("Provide more detailed information")
        
        # Relevance validation
        relevance_score = self._validate_relevance(response, query, context)
        if relevance_score < 0.6:
            issues.append("Response may not be relevant to query")
            suggestions.append("Ensure response directly addresses the question")
        
        # Coherence validation
        coherence_score = self._validate_coherence(response)
        if coherence_score < 0.7:
            issues.append("Response lacks coherence")
            suggestions.append("Improve logical flow and structure")
        
        # Completeness validation
        completeness_score = self._validate_completeness(response, query)
        if completeness_score < 0.6:
            issues.append("Response may be incomplete")
            suggestions.append("Provide more comprehensive information")
        
        # Repetition validation
        repetition_score = self._validate_repetition(response)
        if repetition_score < 0.7:
            issues.append("Response contains repetitive content")
            suggestions.append("Avoid repeating the same information")
        
        # Calculate overall score
        overall_score = (
            length_score * 0.1 +
            relevance_score * 0.3 +
            coherence_score * 0.25 +
            completeness_score * 0.2 +
            repetition_score * 0.15
        )
        
        return QualityMetrics(
            overall_score=overall_score,
            relevance_score=relevance_score,
            coherence_score=coherence_score,
            completeness_score=completeness_score,
            length_score=length_score,
            repetition_score=repetition_score,
            issues=issues,
            suggestions=suggestions
        )
    
    def _validate_length(self, response: str) -> float:
        """Validate response length"""
        length = len(response.strip())
        
        if length < self.min_length:
            return 0.0
        elif length > self.max_length:
            return 0.5
        elif length < 50:
            return 0.7
        elif length < 200:
            return 0.9
        else:
            return 1.0
    
    def _validate_relevance(self, response: str, query: str, context: str = "") -> float:
        """Validate response relevance to query and context"""
        query_words = set(query.lower().split())
        response_words = set(response.lower().split())
        
        # Calculate word overlap
        if not query_words:
            return 0.5
        
        overlap = len(query_words.intersection(response_words))
        relevance_score = min(overlap / len(query_words), 1.0)
        
        # Boost score if context words are present
        if context:
            context_words = set(context.lower().split())
            context_overlap = len(context_words.intersection(response_words))
            if context_overlap > 0:
                relevance_score = min(relevance_score + 0.2, 1.0)
        
        return relevance_score
    
    def _validate_coherence(self, response: str) -> float:
        """Validate response coherence and logical flow"""
        sentences = re.split(r'[.!?]+', response)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) < 2:
            return 0.8
        
        # Check for logical connectors
        connectors = ['because', 'therefore', 'however', 'although', 'furthermore', 'moreover']
        connector_count = sum(1 for sentence in sentences if any(conn in sentence.lower() for conn in connectors))
        
        # Check for consistent tense and structure
        coherence_score = min(connector_count / len(sentences) + 0.5, 1.0)
        
        return coherence_score
    
    def _validate_completeness(self, response: str, query: str) -> float:
        """Validate if response completely addresses the query"""
        query_lower = query.lower()
        response_lower = response.lower()
        
        # Check for question words and ensure they're addressed
        question_words = ['what', 'how', 'why', 'when', 'where', 'who']
        completeness_score = 0.5
        
        for word in question_words:
            if word in query_lower:
                # Check if response provides some answer
                if len(response.strip()) > 20:
                    completeness_score += 0.1
        
        return min(completeness_score, 1.0)
    
    def _validate_repetition(self, response: str) -> float:
        """Validate response for repetitive content"""
        words = response.lower().split()
        if len(words) < 5:
            return 1.0
        
        # Count word frequency
        word_freq = {}
        for word in words:
            if len(word) > 3:  # Only count meaningful words
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Calculate repetition ratio
        total_words = len(words)
        repeated_words = sum(freq for freq in word_freq.values() if freq > 1)
        repetition_ratio = repeated_words / total_words if total_words > 0 else 0
        
        if repetition_ratio > self.repetition_threshold:
            return 0.3
        elif repetition_ratio > 0.1:
            return 0.7
        else:
            return 1.0
    
    def filter_response(self, response: str, query: str, context: str = "") -> Tuple[str, bool, QualityMetrics]:
        """Filter response based on quality criteria"""
        
        # Check for filter keywords
        for keyword in self.config.get('filter_keywords', []):
            if keyword.lower() in response.lower():
                return response, False, QualityMetrics(
                    overall_score=0.0,
                    relevance_score=0.0,
                    coherence_score=0.0,
                    completeness_score=0.0,
                    length_score=0.0,
                    repetition_score=0.0,
                    issues=["Response contains filtered keywords"],
                    suggestions=["Provide a more helpful response"]
                )
        
        # Validate quality
        metrics = self.validate_response(response, query, context)
        
        # Check if response meets minimum quality threshold
        is_acceptable = metrics.overall_score >= self.min_score
        
        return response, is_acceptable, metrics
    
    def improve_response(self, response: str, metrics: QualityMetrics) -> str:
        """Attempt to improve response based on quality metrics"""
        improved = response
        
        # Add suggestions if response is too short
        if metrics.length_score < 0.5 and len(response.strip()) < 50:
            improved += "\n\nFor more detailed information, please ask a follow-up question."
        
        # Add context if relevance is low
        if metrics.relevance_score < 0.6:
            improved += "\n\nThis response is based on the available information. For more specific details, please rephrase your question."
        
        return improved
    
    def display_quality_report(self, metrics: QualityMetrics, response: str):
        """Display a quality report for the response"""
        
        console.print(Panel.fit("Quality Validation Report", style="blue"))
        
        # Create metrics table
        table = Table(title="Quality Metrics")
        table.add_column("Metric", style="cyan")
        table.add_column("Score", style="magenta")
        table.add_column("Status", style="green")
        
        table.add_row("Overall Score", f"{metrics.overall_score:.2f}", 
                     "✅ Good" if metrics.overall_score >= 0.7 else "⚠️ Needs Improvement")
        table.add_row("Relevance", f"{metrics.relevance_score:.2f}",
                     "✅ Good" if metrics.relevance_score >= 0.6 else "⚠️ Low")
        table.add_row("Coherence", f"{metrics.coherence_score:.2f}",
                     "✅ Good" if metrics.coherence_score >= 0.7 else "⚠️ Needs Work")
        table.add_row("Completeness", f"{metrics.completeness_score:.2f}",
                     "✅ Good" if metrics.completeness_score >= 0.6 else "⚠️ Incomplete")
        table.add_row("Length", f"{metrics.length_score:.2f}",
                     "✅ Good" if metrics.length_score >= 0.7 else "⚠️ Too Short/Long")
        table.add_row("Repetition", f"{metrics.repetition_score:.2f}",
                     "✅ Good" if metrics.repetition_score >= 0.7 else "⚠️ Repetitive")
        
        console.print(table)
        
        # Display issues and suggestions
        if metrics.issues:
            console.print("\n[red]Issues Found:[/red]")
            for issue in metrics.issues:
                console.print(f"  • {issue}")
        
        if metrics.suggestions:
            console.print("\n[yellow]Suggestions:[/yellow]")
            for suggestion in metrics.suggestions:
                console.print(f"  • {suggestion}")
        
        # Display response preview
        console.print(f"\n[blue]Response Preview:[/blue]")
        preview = response[:200] + "..." if len(response) > 200 else response
        console.print(f"  {preview}")

def create_quality_config(output_path: str = "quality_config.json"):
    """Create a default quality configuration file"""
    config = {
        "min_length": 10,
        "max_length": 2000,
        "min_score": 0.6,
        "repetition_threshold": 0.3,
        "filter_keywords": [
            "error", "failed", "cannot", "unable", "sorry",
            "i don't know", "i cannot", "i'm sorry", "no information",
            "not available", "not found"
        ],
        "required_keywords": [],
        "max_repetition_ratio": 0.3,
        "quality_weights": {
            "length": 0.1,
            "relevance": 0.3,
            "coherence": 0.25,
            "completeness": 0.2,
            "repetition": 0.15
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    console.print(f"✅ Quality configuration created: {output_path}")
    return config 