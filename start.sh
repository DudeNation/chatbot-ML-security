#!/bin/bash

# Startup script for Chatbot ML Security with configuration validation
# This script ensures the application is properly configured before starting

set -e  # Exit on error

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║       Chatbot ML Security - Startup Validation                ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

# Check if .env file exists
if [ ! -f .env ]; then
    echo "⚠️  WARNING: .env file not found!"
    echo "   Creating from template..."
    if [ -f .env.example ]; then
        cp .env.example .env
        echo "✅ Created .env file from template"
        echo "⚠️  Please edit .env and add your API keys before continuing"
        echo ""
        exit 1
    else
        echo "❌ ERROR: .env.example not found"
        exit 1
    fi
fi

# Validate configuration
echo "🔍 Validating configuration..."
python config_validator.py

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Configuration validation failed!"
    echo "   Please fix the errors above and try again"
    exit 1
fi

echo ""
echo "🏥 Running health check..."
python health_monitor.py > /dev/null 2>&1

if [ $? -ne 0 ]; then
    echo "⚠️  Health monitor check had issues (non-critical)"
else
    echo "✅ Health monitor initialized"
fi

echo ""
echo "🚀 Starting Chatbot ML Security..."
echo "   Access the application at: http://localhost:8000"
echo "   Press Ctrl+C to stop"
echo ""

# Start the application
chainlit run chainlit_app.py -w
