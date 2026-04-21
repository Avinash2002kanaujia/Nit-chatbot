#!/bin/bash

# Quick Start Script for Local Mistral 7B Setup
# This script automates the entire setup process

set -e  # Exit on error

echo ""
echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║  🚀 NIT JSR Chatbot - Local Mistral 7B Setup                         ║"
echo "║  Cost: $0 | Accuracy: 55-65% | Time: 1-3 hours                      ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo ""

# Color codes
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Step 1: Check Python
echo -e "${YELLOW}Step 1: Checking Python...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python 3 not found${NC}"
    exit 1
fi
python3 --version
echo -e "${GREEN}✅ Python found${NC}\n"

# Step 2: Activate venv
echo -e "${YELLOW}Step 2: Activating virtual environment...${NC}"
if [ -d ".venv" ]; then
    source .venv/bin/activate
    echo -e "${GREEN}✅ Virtual environment activated${NC}\n"
else
    echo -e "${RED}❌ Virtual environment not found${NC}"
    echo "   Run: python3 -m venv .venv"
    exit 1
fi

# Step 3: Setup .env
echo -e "${YELLOW}Step 3: Setting up .env file...${NC}"
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo -e "${GREEN}✅ Created .env (edit with your API keys if needed)${NC}"
else
    echo -e "${GREEN}✅ .env already exists${NC}"
fi
echo ""

# Step 4: Install dependencies
echo -e "${YELLOW}Step 4: Installing dependencies...${NC}"
pip install -q -r requirements.txt
echo -e "${GREEN}✅ Dependencies installed${NC}\n"

# Step 5: Check GPU
echo -e "${YELLOW}Step 5: Checking GPU availability...${NC}"
cd app
python3 -c "import torch; print(f'GPU: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
echo ""

# Step 6: Download Mistral
echo -e "${YELLOW}Step 6: Downloading Mistral 7B (5GB, ~10 mins)...${NC}"
python3 setup_huggingface_model.py --download mistralai/Mistral-7B-Instruct-v0.2
echo ""

# Step 7: Test model
echo -e "${YELLOW}Step 7: Testing model inference...${NC}"
python3 setup_huggingface_model.py --test
echo ""

# Step 8: Check for benchmark data
echo -e "${YELLOW}Step 8: Checking benchmark dataset...${NC}"
if [ ! -f "../data/query_benchmark_400.csv" ]; then
    echo -e "${YELLOW}   Generating benchmark dataset...${NC}"
    python3 build_query_dataset.py
fi
echo -e "${GREEN}✅ Benchmark dataset ready${NC}\n"

# Step 9: Fine-tune
echo -e "${YELLOW}Step 9: Fine-tuning Mistral on NIT JSR data...${NC}"
echo "   This will take 30 mins to 2 hours depending on GPU"
read -p "   Start fine-tuning now? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python3 finetune_mistral_lora.py --epochs 3 --batch-size 4
    echo -e "${GREEN}✅ Fine-tuning complete!${NC}\n"
else
    echo "   Skipping fine-tuning (you can run manually later)"
fi

# Step 10: Quick validation
echo -e "${YELLOW}Step 10: Validating on 50-query sample...${NC}"
read -p "   Run validation? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python3 evaluate_local_model.py --limit 50
fi

echo ""
echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║  ✅ Setup Complete!                                                  ║"
echo "║                                                                      ║"
echo "║  Next: Start the Streamlit app                                      ║"
echo "║  $ cd .. && streamlit run app/main.py                               ║"
echo "│                                                                      ║"
echo "║  The app will automatically use your fine-tuned local model!        ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo ""
