#!/usr/bin/env python3
"""
Quality System Test Script

This script tests the complete quality validation and response filtering system,
demonstrating all the implemented features working together.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.quality_validator import QualityValidator, create_quality_config
from src.rag_pipeline_native import RAGEngineNative

console = Console()

def test_quality_validation():
    """Test the quality validation system"""
    
    console.print(Panel.fit("Testing Quality Validation System", style="blue"))
    
    # Create quality config
    create_quality_config()
    
    # Initialize validator
    validator = QualityValidator()
    
    # Test cases
    test_cases = [
        {
            "response": "Procyon is a comprehensive benchmark suite that provides detailed performance analysis.",
            "query": "What is Procyon?",
            "context": "Procyon benchmark suite performance analysis"
        },
        {
            "response": "I don't know the answer to that question.",
            "query": "What is Procyon?",
            "context": "Procyon benchmark suite"
        },
        {
            "response": "Procyon is a benchmark suite. Procyon is a benchmark suite. Procyon is a benchmark suite.",
            "query": "What is Procyon?",
            "context": "Procyon benchmark suite"
        },
        {
            "response": "Procyon is a comprehensive benchmark suite that provides detailed performance analysis and evaluation of various devices. It offers standardized testing methodologies and comprehensive reporting capabilities.",
            "query": "What is Procyon?",
            "context": "Procyon benchmark suite performance analysis"
        }
    ]
    
    results = []
    
    for i, case in enumerate(test_cases, 1):
        console.print(f"\n[bold]Test Case {i}:[/bold]")
        console.print(f"Query: {case['query']}")
        console.print(f"Response: {case['response']}")
        
        # Validate response
        metrics = validator.validate_response(case['response'], case['query'], case['context'])
        
        # Filter response
        filtered_response, is_acceptable, filtered_metrics = validator.filter_response(
            case['response'], case['query'], case['context']
        )
        
        # Try to improve if not acceptable
        if not is_acceptable:
            improved_response = validator.improve_response(case['response'], metrics)
            console.print(f"[yellow]Response improved:[/yellow] {improved_response}")
        
        results.append({
            'case': i,
            'original_score': metrics.overall_score,
            'is_acceptable': is_acceptable,
            'issues': metrics.issues
        })
        
        # Display quality report
        validator.display_quality_report(metrics, case['response'])
    
    return results

def test_rag_with_quality():
    """Test RAG system with quality validation"""
    
    console.print(Panel.fit("Testing RAG System with Quality Validation", style="green"))
    
    try:
        # Initialize RAG engine
        rag_engine = RAGEngineNative(
            model_path="models/llama2-hf",
            vector_store_path="./data/processed_data/vector_store"
        )
        
        # Test queries
        test_queries = [
            "What is Procyon?",
            "Explain the main features of Procyon",
            "How does Procyon work?"
        ]
        
        results = []
        
        for i, query in enumerate(test_queries, 1):
            console.print(f"\n[bold]RAG Test {i}:[/bold] {query}")
            
            # Query with quality validation
            response_chunks = rag_engine.query(
                question=query,
                k=3,
                max_new_tokens=256,
                temperature=0.7,
                enable_quality_validation=True,
                show_quality_report=True
            )
            
            # Collect response
            response = ""
            for chunk in response_chunks:
                response += chunk
            
            results.append({
                'query': query,
                'response': response,
                'length': len(response)
            })
            
            console.print(f"Response length: {len(response)} characters")
        
        return results
        
    except Exception as e:
        console.print(f"[red]Error testing RAG system: {e}[/red]")
        return []

def test_filtering_system():
    """Test the response filtering system"""
    
    console.print(Panel.fit("Testing Response Filtering System", style="yellow"))
    
    validator = QualityValidator()
    
    # Test filter keywords
    filter_test_cases = [
        "I'm sorry, I cannot answer that question.",
        "I don't know the answer to your query.",
        "Error: Unable to process request.",
        "Procyon is a comprehensive benchmark suite.",
        "Failed to generate response."
    ]
    
    console.print("\n[bold]Testing Filter Keywords:[/bold]")
    
    for i, response in enumerate(filter_test_cases, 1):
        filtered_response, is_acceptable, metrics = validator.filter_response(
            response, "Test query", "Test context"
        )
        
        status = "✅ ACCEPTED" if is_acceptable else "❌ FILTERED"
        console.print(f"Test {i}: {status} - {response[:50]}...")
        
        if not is_acceptable:
            console.print(f"  Reason: {metrics.issues[0] if metrics.issues else 'Unknown'}")

def display_summary(quality_results, rag_results):
    """Display test summary"""
    
    console.print(Panel.fit("Test Summary", style="bold blue"))
    
    # Quality validation summary
    avg_quality_score = sum(r['original_score'] for r in quality_results) / len(quality_results)
    acceptable_count = sum(1 for r in quality_results if r['is_acceptable'])
    
    console.print(f"\n[bold]Quality Validation Results:[/bold]")
    console.print(f"Average Quality Score: {avg_quality_score:.2f}")
    console.print(f"Acceptable Responses: {acceptable_count}/{len(quality_results)}")
    
    # RAG system summary
    if rag_results:
        avg_response_length = sum(r['length'] for r in rag_results) / len(rag_results)
        console.print(f"\n[bold]RAG System Results:[/bold]")
        console.print(f"Average Response Length: {avg_response_length:.0f} characters")
        console.print(f"Successful Queries: {len(rag_results)}")
    
    # Overall assessment
    console.print(f"\n[bold]Overall Assessment:[/bold]")
    if avg_quality_score >= 0.7 and acceptable_count >= len(quality_results) * 0.8:
        console.print("✅ EXCELLENT: Quality system working well!", style="bold green")
    elif avg_quality_score >= 0.5 and acceptable_count >= len(quality_results) * 0.6:
        console.print("⚠️ GOOD: Quality system working with some issues", style="bold yellow")
    else:
        console.print("❌ NEEDS IMPROVEMENT: Quality system needs tuning", style="bold red")

def main():
    """Run all quality system tests"""
    
    console.print(Panel.fit("Quality System Comprehensive Test", style="bold blue"))
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        # Test quality validation
        task1 = progress.add_task("Testing quality validation...", total=None)
        quality_results = test_quality_validation()
        progress.update(task1, completed=True)
        
        # Test filtering
        task2 = progress.add_task("Testing response filtering...", total=None)
        test_filtering_system()
        progress.update(task2, completed=True)
        
        # Test RAG with quality
        task3 = progress.add_task("Testing RAG with quality validation...", total=None)
        rag_results = test_rag_with_quality()
        progress.update(task3, completed=True)
    
    # Display summary
    display_summary(quality_results, rag_results)
    
    console.print("\n✅ Quality system test completed successfully!", style="bold green")

if __name__ == "__main__":
    main() 