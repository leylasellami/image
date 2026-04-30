#!/bin/bash
echo "============================================"
echo "  Image Forensics Platform"
echo "============================================"
echo ""

pip install -r requirements.txt

echo ""
echo "Starting server..."
python main.py
