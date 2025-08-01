#!/usr/bin/env python3
"""
Simple Generation Test Script

This script tests basic model generation with the native Llama-2 model.
It helps debug model loading and generation issues.

Usage:
    python tests/test_simple_generation.py
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rich.console import Console
from rich.panel import Panel

console = Console()

def test_simple_generation():
    """Test basic model generation with simple prompts"""
    
    console.print(Panel.fit("Simple Generation Test", style="blue"))
    
    # Test native Llama-2 model
    model_path = "models/llama2-hf"
    
    if not Path(model_path).exists():
        console.print(f"Model not found: {model_path}", style="yellow")
        console.print("Run 'python rag_cli.py download-model' first", style="yellow")
        return
    
    test_prompts = [
        "Hello, how are you?",
        "What is 2+2?",
        "Explain quantum computing in simple terms."
    ]
    
    console.print(f"\nTesting model: {model_path}", style="bold blue")
    
    try:
        # Load the model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        console.print("✅ Model loaded successfully", style="green")
        
        # Test each prompt
        for i, prompt in enumerate(test_prompts, 1):
            console.print(f"\nTest {i}: {prompt}")
            
            try:
                # Create Llama-2 chat format
                formatted_prompt = f"<s>[INST] {prompt} [/INST]"
                
                # Tokenize
                inputs = tokenizer(formatted_prompt, return_tensors="pt", truncation=False)
                device = next(model.parameters()).device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # Generate
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=50,
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id,
                        repetition_penalty=1.1,
                        top_p=0.9,
                        top_k=50
                    )
                
                # Decode response
                generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Extract response (remove prompt)
                if "[/INST]" in generated_text:
                    response = generated_text.split("[/INST]")[-1].strip()
                else:
                    response = generated_text
                
                console.print(f"Response: {response}", style="green")
                
            except Exception as e:
                console.print(f"Error: {e}", style="red")
                
    except Exception as e:
        console.print(f"Failed to load model: {e}", style="red")

if __name__ == "__main__":
    test_simple_generation() 