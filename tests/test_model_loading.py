"""
Test Model Loading Script

This script tests the native Llama-2 model loading
"""

import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

console = Console()

def test_model_loading():
    """Test native Llama-2 model loading"""
    console.print(Panel(
        "Testing Native Llama-2 Model Loading\n\n"
        "This script will test if the native model loading works correctly.",
        title="Model Loading Test",
        border_style="blue"
    ))
    
    try:
        model_path = "models/llama2-hf"
        
        if not Path(model_path).exists():
            console.print(f"Model not found: {model_path}", style="yellow")
            console.print("Run 'python rag_cli.py download-model' first", style="yellow")
            return False
        
        # Test tokenizer loading
        console.print("Testing tokenizer loading...", style="blue")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        console.print("✅ Tokenizer loaded successfully", style="green")
        
        # Test model loading
        console.print("Testing model loading...", style="blue")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        console.print("✅ Model loaded successfully", style="green")
        
        # Test basic generation
        console.print("Testing basic generation...", style="blue")
        test_prompt = "<s>[INST] Hello, how are you? [/INST]"
        inputs = tokenizer(test_prompt, return_tensors="pt", truncation=False)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=20,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        console.print("✅ Generation test passed", style="green")
        # Escape special characters for Rich
        safe_text = generated_text.replace("[", "\\[").replace("]", "\\]")
        console.print(f"Generated text: {safe_text[:100]}...", style="dim")
        
        return True
        
    except Exception as e:
        console.print(f"Test failed: {e}", style="red")
        return False

def main():
    """Main function"""
    success = test_model_loading()
    
    if success:
        console.print(Panel(
            "Model loading test passed!\n"
            "The native Llama-2 model is working correctly.",
            title="Test Passed",
            border_style="green"
        ))
        return 0
    else:
        console.print(Panel(
            "Model loading test failed!\n"
            "Please check the error message above.",
            title="Test Failed",
            border_style="red"
        ))
        return 1

if __name__ == "__main__":
    sys.exit(main()) 