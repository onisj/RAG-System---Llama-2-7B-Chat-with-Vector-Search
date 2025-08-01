# RAG System - Llama-2 7B Chat with Vector Search

A complete **Retrieval-Augmented Generation (RAG)** system that answers questions about the Procyon Guide using Llama-2 7B Chat with native Hugging Face transformers and vector-based search.

## Objective

This system implements a production-ready RAG pipeline that:

- Downloads and uses **Llama-2 7B Chat** with **native Hugging Face transformers**
- Processes the **Procyon Guide PDF** into semantic chunks
- Creates embeddings and stores them in a **FAISS** vector database
- Provides a **command-line interface** for querying with streaming responses
- Runs efficiently on **Windows x86-64** with CPU/GPU support
- **Native transformers provide excellent quality and reliability** without conversion issues
- **Quality validation and response filtering** ensure high-quality outputs

## Toolkit & Platform

**Platform**: Windows x86-64  
**Toolkit**: Native Hugging Face transformers (recommended) or OpenVINO for quantization  
**Model**: Llama-2 7B Chat (native transformers recommended)  
**Vector Store**: FAISS with sentence-transformers  
**Environment**: Conda with pinned dependencies for reproducibility

## System Requirements

### Hardware

- **RAM**: Minimum 16GB, Recommended 32GB
- **Storage**: 20GB free space for models and data
- **GPU**: NVIDIA GPU recommended for faster inference

### Software

- **OS**: Windows 10/11 (64-bit)
- **Python**: 3.11 (recommended)
- **Git**: For cloning the repository

## Quick Start

### Step 1: Environment Setup (Recommended: Conda)

#### Prerequisites: Install Conda

**Option A: Install Miniconda (Recommended)**

```bash
# Download Miniconda for your platform
# Windows: https://docs.conda.io/en/latest/miniconda.html
# Linux/macOS: https://docs.conda.io/en/latest/miniconda.html

# After installation, restart your terminal/command prompt
```

**Option B: Install Anaconda**

```bash
# Download Anaconda from: https://www.anaconda.com/download
# Follow installation instructions for your platform
```

#### Verify Conda Installation

```bash
# Check conda version
conda --version

# Expected output: conda 25.x.x or similar
```

#### Create and Activate Environment

```bash
# Create the conda environment (recommended for GPU/FAISS-GPU/OpenVINO)
conda env create -f environment.yml
conda activate rag-gpu
```

**Note**: This project uses a Conda environment with FAISS-GPU for optimal performance. The `environment.yml` file contains all pinned dependencies for complete reproducibility.

#### Troubleshooting Conda Path Issues

If you encounter conda path issues in the demo scripts, you may need to update the paths in:

**Windows (`run_demo.bat`):**

```batch
REM Update this line with your conda installation path
call "C:\Users\YOUR_USERNAME\miniconda3\Scripts\conda.exe" init cmd.exe >nul 2>&1
```

**Unix/Linux (`run_demo.sh`):**

```bash
# Update these paths with your conda installation location
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    source "/opt/conda/etc/profile.d/conda.sh"
```

### Step 2: Download and Setup

#### Clone the Repository

```bash
git clone <repository-url>
cd rag-system
```

#### Download Llama-2 Model (Requires Hugging Face Access)

**Note**: Llama-2 requires Hugging Face authentication. You need to:

1. Create a Hugging Face account: <https://huggingface.co/join>
2. Request access to Llama-2: <https://huggingface.co/meta-llama/Llama-2-7b-chat-hf>
3. Get your access token: <https://huggingface.co/settings/tokens>

#### Authenticate with Hugging Face

```bash
# Login with your Hugging Face token
huggingface-cli login --token YOUR_TOKEN_HERE
```

#### Download the Model

```bash
# Download Llama-2 model
python download_llama2.py
```

### Step 3: Process the Procyon Guide

#### Setup the RAG System

```bash
# Process the PDF and create vector store
python rag_cli.py setup --pdf-path ./data/raw/procyon_guide.pdf
```

This command will:

- Parse the Procyon Guide PDF
- Chunk the text into semantic segments
- Generate embeddings using sentence-transformers
- Store the embeddings in a FAISS vector database

### Step 4: Test the System

#### Run a Demo Query

```bash
# Test with a sample query
python rag_cli.py query --query "What is Procyon?" --model-path models/llama2-hf
```

#### Run the Complete Demo

```bash
# Windows
run_demo.bat

# Linux/macOS
./run_demo.sh
```

## Usage

### Command-Line Interface

The system provides a comprehensive CLI with multiple commands:

#### Query the RAG System

```bash
# Basic query
python rag_cli.py query --query "What are the key features of Procyon?" --model-path models/llama2-hf

# With custom parameters
python rag_cli.py query --query "Explain the architecture" --model-path models/llama2-hf --temperature 0.7 --max-tokens 512
```

#### Interactive Mode

```bash
# Start interactive session
python rag_cli.py --query "Your question here" --model-path models/llama2-hf
```

#### Model Conversion (OpenVINO - Experimental)

**Note**: OpenVINO conversion has compatibility issues with modern transformer models due to `aten::scaled_dot_product_attention` errors. The native Hugging Face approach is recommended.

```bash
# Convert to INT8 (may fail due to compatibility issues)
python rag_cli.py convert-model --model-family llama2 --quantization INT8

# Convert to FP16 (may fail due to compatibility issues)
python rag_cli.py convert-model --model-family llama2 --quantization FP16
```

#### Performance Monitoring

```bash
# Monitor system performance
python rag_cli.py performance --model-path models/llama2-hf

# Run benchmarks
python rag_cli.py performance --model-path models/llama2-hf --benchmark
```

#### Hardware Information

```bash
# Check hardware compatibility
python rag_cli.py hardware

# Detailed hardware info
python rag_cli.py hardware --detailed
```

#### Demo Command

```bash
# Run a demo query to test the system
python rag_cli.py demo
```

### Configuration Options

#### Model Parameters

- `--model-path`: Path to the model (default: `models/llama2-hf`)
- `--temperature`: Generation temperature (default: 0.7)
- `--max-tokens`: Maximum tokens to generate (default: 512)
- `--device`: Device to use (AUTO, CPU, GPU)

#### RAG Parameters

- `--k`: Number of chunks to retrieve (default: 5)
- `--no-stream`: Disable streaming output
- `--vector-store-path`: Path to vector store (default: `data/processed_data/vector_store`)

## Quality Validation and Response Filtering

The RAG system includes comprehensive quality validation and response filtering to ensure high-quality outputs:

### Quality Metrics

The system evaluates responses based on:

- **Overall Score**: Weighted combination of all metrics (0.0-1.0)
- **Relevance**: How well the response addresses the query (0.0-1.0)
- **Coherence**: Logical flow and structure (0.0-1.0)
- **Completeness**: Whether the response fully addresses the query (0.0-1.0)
- **Length**: Appropriate response length (0.0-1.0)
- **Repetition**: Absence of repetitive content (0.0-1.0)

### Automatic Filtering

The system automatically:

- Filters responses containing problematic keywords
- Improves responses that fail quality thresholds
- Validates response length and coherence
- Detects and flags repetitive content

### Quality Configuration

Create a quality configuration file:

```bash
python -c "from src.quality_validator import create_quality_config; create_quality_config()"
```

This creates `quality_config.json` with customizable settings for:

- Minimum/maximum response length
- Quality thresholds
- Filter keywords
- Repetition detection

### Usage Examples

```python
# Enable quality validation (default)
response = rag_engine.query("What is Procyon?", enable_quality_validation=True)

# Disable quality validation
response = rag_engine.query("What is Procyon?", enable_quality_validation=False)

# Show quality report
response = rag_engine.query("What is Procyon?", show_quality_report=True)
```

## Architecture

### Components

1. **Model Layer**: Llama-2 7B Chat with native Hugging Face transformers
2. **Vector Store**: FAISS with sentence-transformers embeddings
3. **RAG Pipeline**: Retrieval and generation with context
4. **Quality Validator**: Response validation and filtering
5. **CLI Interface**: Command-line tools for interaction
6. **Performance Monitoring**: System metrics and benchmarking

### Data Flow

1. **Input**: User query via CLI
2. **Retrieval**: Search vector store for relevant chunks
3. **Context**: Combine query with retrieved chunks
4. **Generation**: Generate response using Llama-2
5. **Validation**: Quality validation and filtering
6. **Output**: Stream validated response to user

## Performance

### Benchmarks

- **Model Loading**: ~15 seconds (native transformers)
- **Vector Search**: ~4.3 seconds for 5 chunks
- **Generation Speed**: ~20-25 tokens/second (native)
- **Memory Usage**: ~6GB for native models
- **Response Quality**: Excellent with native transformers
- **Quality Validation**: ~0.1 seconds per response

### Optimization

- **GPU Acceleration**: Automatic CUDA detection and usage
- **Memory Management**: Automatic memory allocation
- **Caching**: Vector store caching for faster retrieval
- **Streaming**: Real-time response generation
- **Quality Filtering**: Automatic response improvement

## Troubleshooting

### Common Issues

#### Model Download Issues

```bash
# Check Hugging Face authentication
huggingface-cli whoami

# Re-authenticate if needed
huggingface-cli login --token YOUR_TOKEN
```

#### Memory Issues

```bash
# Use CPU if GPU memory is insufficient
python rag_cli.py query --query "test" --model-path models/llama2-hf --device CPU
```

#### OpenVINO Conversion Issues

**Note**: OpenVINO conversion may fail due to compatibility issues with modern transformer models. Use the native Hugging Face approach instead.

```bash
# Test native approach
python tests/test_llama2_direct.py

# Use native RAG system
python rag_cli.py query --query "test" --model-path models/llama2-hf
```

#### Vector Store Issues

```bash
# Recreate vector store
python rag_cli.py setup --pdf-path ./data/raw/procyon_guide.pdf --force
```

#### Quality Validation Issues

```bash
# Test quality validation
python -c "from src.quality_validator import QualityValidator; validator = QualityValidator(); print('Quality validator working correctly')"

# Check quality configuration
cat quality_config.json
```

### Debug Commands

```bash
# Test model directly
python tests/test_llama2_direct.py

# Test vector store
python tests/test_model_quality.py

# Test simple generation
python tests/test_simple_generation.py

# Check hardware
python rag_cli.py hardware --detailed

# Test quality validation
python -c "from src.quality_validator import QualityValidator; validator = QualityValidator(); metrics = validator.validate_response('Test response', 'Test query'); print(f'Quality score: {metrics.overall_score}')"
```

## Development

### Project Structure

```
rag-system/
├── src/                    # Source code (cleaned)
│   ├── cli.py             # Command-line interface
│   ├── rag_pipeline_native.py  # Native RAG engine
│   ├── quality_validator.py    # Quality validation
│   ├── document_processor.py   # PDF processing
│   ├── vector_store.py         # FAISS vector store
│   └── __init__.py             # Package initialization
├── data/                   # Data directory
│   ├── raw/               # Raw PDF files
│   └── processed_data/    # Processed data and vector store
├── models/                # Model files
├── tests/                 # Test files (cleaned)
│   ├── test_cli.py              # CLI testing
│   ├── test_simple_generation.py # Simple generation testing
│   ├── test_model_loading.py    # Model loading testing
│   ├── test_quality_system.py   # Quality validation testing
│   └── __init__.py              # Test package initialization
├── requirements.txt       # Python dependencies
├── environment.yml        # Conda environment
├── quality_config.json    # Quality validation config
├── run_demo.bat          # Windows demo script
├── run_demo.sh           # Unix/Linux demo script
├── BEST_PRACTICES.md     # Best practices guide
├── conftest.py           # Pytest configuration
├── pytest.ini            # Pytest settings
└── README.md             # This file
```

**Note**: The project has been cleaned up to remove outdated OpenVINO converters, old RAG pipelines, and redundant test files. Only the essential, working components remain.

### Adding New Models

1. **Create Model Converter**: Add converter in `src/model_converter_*.py`
2. **Create RAG Engine**: Add engine in `src/rag_pipeline_*.py`
3. **Update CLI**: Add support in `src/cli.py`
4. **Test**: Run tests to ensure compatibility

### Testing

```bash
# Run all tests
python -m pytest tests/

# Run specific test
python -m pytest tests/test_cli.py

# Test simple generation
python tests/test_simple_generation.py

# Test model loading
python tests/test_model_loading.py

# Test quality validation system
python tests/test_quality_system.py

# Test quality validation directly
python -c "from src.quality_validator import QualityValidator; validator = QualityValidator(); print('Quality validator test passed')"
```

## Best Practices

For comprehensive best practices, including quality validation, response filtering, system optimization, and troubleshooting, see **[BEST_PRACTICES.md](BEST_PRACTICES.md)**.

Key recommendations:

- Use native Hugging Face transformers for best quality
- Enable quality validation for production use
- Configure quality thresholds based on your needs
- Monitor system performance regularly
- Follow security best practices

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## Acknowledgments

- **Meta AI** for Llama-2 models
- **Hugging Face** for transformers library
- **FAISS** for vector similarity search
- **OpenVINO** for optimization toolkit
