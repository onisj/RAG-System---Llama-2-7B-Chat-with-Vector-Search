#!/usr/bin/env python3
"""
Test Llama-2 model directly with Hugging Face transformers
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

def test_llama2_direct():
    """Test Llama-2 model directly with transformers"""
    
    console.print(Panel.fit("Testing Llama-2 Model Directly", style="blue"))
    
    try:
        # Load model and tokenizer
        model_path = "models/llama2-hf"
        console.print(f"Loading model from: {model_path}", style="blue")
        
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
        
        # Get device
        device = next(model.parameters()).device
        console.print(f"Model device: {device}", style="dim")
        
        # Test prompts
        test_prompts = [
            "<s>[INST] Hello, how are you? [/INST]",
            "<s>[INST] What is 2+2? [/INST]",
            "<s>[INST] Explain quantum computing in simple terms. [/INST]"
        ]
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\n🧪 Test {i}: {prompt}")
            
            # Tokenize
            inputs = tokenizer(prompt, return_tensors="pt", max_length=256, truncation=True)
            
            # Move inputs to same device as model
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Generate
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=50,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            # Decode
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f"Generated: {generated_text}")
        
        console.print(Panel.fit("✅ Llama-2 model works correctly with transformers!", style="green"))
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        raise

if __name__ == "__main__":
    test_llama2_direct() 