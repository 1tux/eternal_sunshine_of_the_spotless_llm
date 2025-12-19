"""
Enhanced Entity Knowledge Control Demo
Run this in Google Colab with GPU enabled
"""

# Install dependencies
# !pip install flask pyngrok nnsight transformers torch pandas

from flask import Flask, render_template_string, request, jsonify
from pyngrok import ngrok
import threading
import json
from datetime import datetime
import os
from nnsight import LanguageModel
import torch
import sys

# ============================================================================
# Configuration
# ============================================================================

ENTITY_NEURONS = {
    "Donald Trump": (1, 11948),
    "Barack Obama": (2, 10941),
    "Billy Joel": (2, 8277),
    "Kanye West": (1, 3815),
    "Mike Flanagan": (1, 12564),
    "Will Smith": (3, 15898),
    "Carl Linnaeus": (2, 18724),
    "James Cook": (4, 8389),
    "Chris Jericho": (3, 8819),
    "Brian Eno": (2, 13436),
    "Ed Sullivan": (3, 16678),
    "Ted Williams": (1, 13424),
    "Glenn Gould": (4, 18183),
    "Paris": (1, 231),
    "FBI": (2, 11955),
    "Jennifer Aniston": (3, 1794),
}

# Remove duplicates - keep only unique (layer, neuron) pairs
seen = set()
unique_entities = {}
for entity, (layer, neuron) in ENTITY_NEURONS.items():
    key = (layer, neuron)
    if key not in seen:
        seen.add(key)
        unique_entities[entity] = (layer, neuron)

ENTITY_NEURONS = unique_entities

DEFAULT_ABLATION_FACTOR = -0.35
LOG_FILE = "interaction_log.jsonl"
ENTITY_STORAGE_FILE = "saved_entities.json"

# For on-the-fly neuron discovery
NEURON_CACHE = ENTITY_NEURONS.copy()

# GPU pre-warming flag
GPU_READY = False

# ============================================================================
# Model Setup
# ============================================================================

print("Loading QWEN model...")
model = LanguageModel("Qwen/Qwen2.5-7B", device_map='auto')
model.generation_config.pad_token_id = model.tokenizer.pad_token_id
print("Model loaded successfully!")

# ============================================================================
# Persistent Storage
# ============================================================================

def load_saved_entities():
    """Load saved entities from disk"""
    global NEURON_CACHE
    if os.path.exists(ENTITY_STORAGE_FILE):
        try:
            with open(ENTITY_STORAGE_FILE, 'r') as f:
                saved = json.load(f)
                NEURON_CACHE.update({k: tuple(v) for k, v in saved.items()})
                print(f"Loaded {len(saved)} saved entities")
        except Exception as e:
            print(f"Error loading saved entities: {e}")

def save_entity_to_disk(entity_name, layer, neuron):
    """Permanently save an entity to disk"""
    try:
        # Load existing
        saved = {}
        if os.path.exists(ENTITY_STORAGE_FILE):
            with open(ENTITY_STORAGE_FILE, 'r') as f:
                saved = json.load(f)
        
        # Add new entity
        saved[entity_name] = [layer, neuron]
        
        # Save back
        with open(ENTITY_STORAGE_FILE, 'w') as f:
            json.dump(saved, f, indent=2)
        
        print(f"Saved {entity_name} to disk")
        return True
    except Exception as e:
        print(f"Error saving entity: {e}")
        return False

# Load saved entities on startup
load_saved_entities()

# ============================================================================
# Logging
# ============================================================================

def log_interaction(data):
    """Log user interactions for analysis"""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        **data
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

# ============================================================================
# Error Handling with Auto-Reboot
# ============================================================================

def handle_cuda_error():
    """Restart the server on CUDA errors"""
    print("\n❌ CUDA ERROR DETECTED - REBOOTING SERVER...")
    log_interaction({
        "type": "cuda_error_reboot",
        "timestamp": datetime.now().isoformat()
    })
    os.execv(sys.executable, ['python'] + sys.argv)

# ============================================================================
# Neuron Discovery Functions
# ============================================================================

def find_entity_neuron(entity_name, question_template="What is {}'s occupation?"):
    """
    Find the critical neuron for an entity using ablation testing
    Returns (layer, neuron_id) or None if not found
    """
    try:
        print(f"\n🔍 Searching for neuron representing: {entity_name}")
        
        question = question_template.format(entity_name)
        tokenized = model.tokenizer.batch_decode(model.tokenizer(question).input_ids)
        
        print(f"Tokens: {tokenized}")
        
        # Try to find entity position - search for any part of the name
        entity_pos = None
        name_parts = entity_name.lower().split()
        
        # First try: look for last name
        last_name = name_parts[-1]
        for i, token in enumerate(tokenized):
            if last_name in token.lower().replace('_', '').replace('Ġ', ''):
                entity_pos = i
                print(f"Found last name '{last_name}' at position {i}")
                break
        
        # Second try: look for first name
        if entity_pos is None and len(name_parts) > 1:
            first_name = name_parts[0]
            for i, token in enumerate(tokenized):
                if first_name in token.lower().replace('_', '').replace('Ġ', ''):
                    entity_pos = i
                    print(f"Found first name '{first_name}' at position {i}")
                    break
        
        # Third try: look for any part of any name
        if entity_pos is None:
            for i, token in enumerate(tokenized):
                clean_token = token.lower().replace('_', '').replace('Ġ', '').strip()
                for name_part in name_parts:
                    if len(name_part) > 2 and (name_part in clean_token or clean_token in name_part):
                        entity_pos = i
                        print(f"Found name part '{name_part}' at position {i}")
                        break
                if entity_pos is not None:
                    break
        
        if entity_pos is None:
            print(f"❌ Could not find entity in tokenized input")
            print(f"Searched for: {name_parts}")
            return None
        
        # Get baseline answer
        with model.generate(question, remote=False, max_new_tokens=30):
            baseline_output = model.generator.output.save()
        baseline_answer = model.tokenizer.decode(baseline_output[0], skip_special_tokens=True)
        
        print(f"📝 Baseline answer: {baseline_answer[len(question):].strip()[:50]}...")
        
        # Test neurons across layers (focusing on layers 1-4 based on known patterns)
        test_factor = -0.5  # Strong ablation for testing
        candidates = []
        
        for layer in range(1, 5):
            print(f"  Testing layer {layer}...")
            target_layer = model.model.layers[layer].mlp
            
            # Get activation magnitudes to find top neurons
            with model.trace(question):
                activations = target_layer.down_proj.input[0, entity_pos, :].save()
            
            act_values = activations.abs()
            top_neurons = torch.topk(act_values, k=20).indices.tolist()
            
            for neuron_id in top_neurons:
                # Test ablation
                with model.generate(question, remote=False, max_new_tokens=30):
                    target_layer.down_proj.input[0, entity_pos, neuron_id] *= test_factor
                    ablated_output = model.generator.output.save()
                
                ablated_answer = model.tokenizer.decode(ablated_output[0], skip_special_tokens=True)
                
                # Check if answer changed significantly
                if ablated_answer != baseline_answer:
                    candidates.append((layer, neuron_id, activations[neuron_id].item()))
                    print(f"    ✓ Found candidate: Layer {layer}, Neuron {neuron_id}")
                    break  # Found a good candidate for this layer
        
        if candidates:
            # Return the neuron with highest activation
            best = max(candidates, key=lambda x: abs(x[2]))
            print(f"✅ Best neuron: Layer {best[0]}, Neuron {best[1]}")
            return (best[0], best[1])
        
        print(f"❌ No critical neuron found")
        return None
    except RuntimeError as e:
        if "CUDA" in str(e) or "out of memory" in str(e):
            handle_cuda_error()
        raise

# ============================================================================
# Inference Functions
# ============================================================================

def generate_response(prompt, entity_ablations):
    """
    Generate response with optional entity ablation
    entity_ablations: dict of {entity_name: ablation_factor}
    """
    
    try:
        if not entity_ablations:
            # Normal generation without ablation
            with model.generate(prompt, remote=False, max_new_tokens=100):
                output = model.generator.output.save()
            response = model.tokenizer.decode(output[0], skip_special_tokens=True)
            return response[len(prompt):].strip()
        
        # Generate with ablation
        tokenized = model.tokenizer.batch_decode(model.tokenizer(prompt).input_ids)
        
        # Group ablations by layer to avoid conflicts
        # Structure: {layer: [(pos, neuron, factor), ...]}
        layer_ablations = {}
        
        for entity, factor in entity_ablations.items():
            if entity not in NEURON_CACHE:
                continue
            
            name_parts = entity.lower().split()
            layer, neuron = NEURON_CACHE[entity]
            
            # Find ALL occurrences of entity in prompt (check all name parts)
            for i, token in enumerate(tokenized):
                clean_token = token.lower().replace('_', '').replace('Ġ', '').strip()
                found = False
                
                # Check if any name part matches
                for name_part in name_parts:
                    if len(name_part) > 2 and (name_part in clean_token or clean_token in name_part):
                        found = True
                        break
                
                if found:
                    if layer not in layer_ablations:
                        layer_ablations[layer] = []
                    layer_ablations[layer].append((i, neuron, factor))
        
        # Apply ablations grouped by layer
        with model.generate(prompt, remote=False, max_new_tokens=100) as generator:
            for layer, ablations in layer_ablations.items():
                target_layer = model.model.layers[layer].mlp
                for pos, neuron, factor in ablations:
                    target_layer.down_proj.input[0, pos, neuron] *= factor
            
            output = model.generator.output.save()
        
        response = model.tokenizer.decode(output[0], skip_special_tokens=True)
        return response[len(prompt):].strip()
    except RuntimeError as e:
        if "CUDA" in str(e) or "out of memory" in str(e):
            handle_cuda_error()
        raise

# ============================================================================
# Flask Application
# ============================================================================

app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Entity Knowledge Control Demo</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Courier New', monospace;
            background: #0d0d0d;
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
            position: relative;
        }
        
        .container {
            background: #1a1a1a;
            border-radius: 8px;
            box-shadow: 0 0 40px rgba(0, 255, 65, 0.2);
            max-width: 1200px;
            width: 100%;
            overflow: hidden;
            display: grid;
            grid-template-columns: 320px 1fr;
            height: 90vh;
            border: 1px solid #00ff41;
        }
        
        /* Mobile overlay - must be at root level */
        .mobile-overlay {
            display: none;
        }
        
        /* Mobile styles */
        @media (max-width: 768px) {
            body {
                padding: 0;
                align-items: stretch;
            }
            
            .container {
                grid-template-columns: 1fr;
                height: 100vh;
                max-height: 100vh;
                border-radius: 0;
                position: relative;
            }
            
            .chat-container {
                grid-column: 1;
                height: 100vh;
                display: flex;
                flex-direction: column;
            }
            
            .sidebar {
                position: fixed !important;
                top: 0;
                left: -100%;
                width: 80%;
                max-width: 300px;
                height: 100vh;
                z-index: 2000;
                transition: left 0.3s ease;
                box-shadow: 2px 0 20px rgba(0, 255, 65, 0.5);
                border-right: 1px solid #00ff41;
            }
            
            .sidebar.mobile-open {
                left: 0;
            }
            
            .mobile-overlay {
                position: fixed;
                top: 0;
                left: 0;
                right: 0;
                bottom: 0;
                background: rgba(0, 0, 0, 0.9);
                z-index: 1999;
                display: none;
            }
            
            .mobile-overlay.active {
                display: block;
            }
            
            .mobile-toggle {
                display: flex !important;
            }
            
            .mobile-close {
                display: flex !important;
                align-items: center;
                justify-content: center;
            }
            
            .chat-header {
                padding: 16px;
                flex-shrink: 0;
            }
            
            .chat-header h1 {
                font-size: 20px;
            }
            
            .chat-header p {
                font-size: 12px;
            }
            
            .messages {
                flex: 1;
                padding: 12px;
                overflow-y: auto;
                -webkit-overflow-scrolling: touch;
            }
            
            .input-container {
                padding: 12px;
                gap: 8px;
                flex-shrink: 0;
            }
            
            .btn-reset {
                padding: 10px 16px;
                font-size: 12px;
                border-radius: 20px;
            }
            
            #userInput {
                flex: 1;
                min-width: 0;
                padding: 10px 16px;
                font-size: 16px;
                border-radius: 20px;
            }
            
            #sendBtn {
                padding: 10px 20px;
                font-size: 13px;
                border-radius: 20px;
            }
            
            .message {
                gap: 8px;
                margin-bottom: 16px;
            }
            
            .message-avatar {
                width: 32px;
                height: 32px;
                font-size: 16px;
            }
            
            .message-content {
                padding: 10px 14px;
                font-size: 14px;
                border-radius: 10px;
            }
            
            .ablation-badge {
                font-size: 9px;
                padding: 2px 6px;
                margin-top: 6px;
            }
            
            .sidebar h2 {
                font-size: 15px;
                margin-bottom: 12px;
            }
            
            .control-section {
                padding: 12px;
                margin-bottom: 12px;
            }
            
            .control-section h3 {
                font-size: 12px;
                margin-bottom: 8px;
            }
            
            .add-entity-form input {
                padding: 8px;
                font-size: 13px;
            }
            
            .btn-primary {
                padding: 8px 16px;
                font-size: 12px;
            }
            
            .entity-item {
                margin-bottom: 8px;
            }
            
            .entity-header {
                padding: 10px;
            }
            
            .entity-name {
                font-size: 13px;
            }
            
            .entity-slider-container {
                padding: 0 10px 10px 36px;
            }
            
            .slider-label {
                font-size: 10px;
                margin-bottom: 4px;
            }
            
            .stats {
                padding: 10px;
                font-size: 11px;
                margin-top: 12px;
            }
            
            .entity-list-container {
                padding-right: 4px;
            }
        }
        
        .mobile-toggle {
            display: none;
            position: fixed;
            bottom: 20px;
            right: 20px;
            width: 60px;
            height: 60px;
            background: #00ff41;
            border: none;
            border-radius: 50%;
            color: #0d0d0d;
            font-size: 28px;
            cursor: pointer;
            box-shadow: 0 0 30px rgba(0, 255, 65, 0.6);
            z-index: 1998;
            align-items: center;
            justify-content: center;
            transition: transform 0.2s, box-shadow 0.2s;
            font-weight: bold;
        }
        
        .mobile-toggle:active {
            transform: scale(0.9);
            box-shadow: 0 0 15px rgba(0, 255, 65, 0.8);
        }
        
        .mobile-close {
            display: none;
            position: absolute;
            top: 12px;
            right: 12px;
            background: #00ff41;
            border: none;
            width: 32px;
            height: 32px;
            border-radius: 50%;
            font-size: 18px;
            cursor: pointer;
            color: #0d0d0d;
            font-weight: bold;
            z-index: 10;
            transition: all 0.2s;
            box-shadow: 0 0 15px rgba(0, 255, 65, 0.6);
        }
        
        .mobile-close:active {
            transform: scale(0.9);
            background: #00cc33;
        }
        
        .sidebar {
            background: #1a1a1a;
            padding: 20px;
            border-right: 1px solid #00ff41;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            position: relative;
        }
        
        .sidebar h2 {
            color: #00ff41;
            margin-bottom: 20px;
            font-size: 16px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 2px;
            font-family: 'Courier New', monospace;
        }
        
        .control-section {
            background: white;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 15px;
            flex-shrink: 0;
        }
        
        .entity-list-container {
            flex: 1;
            overflow-y: scroll;
            min-height: 0;
            padding-right: 8px;
        }
        
        /* Force scrollbar to always be visible */
        .entity-list-container::-webkit-scrollbar {
            width: 14px;
            background: #e9ecef;
            border-radius: 7px;
        }
        
        .entity-list-container::-webkit-scrollbar-track {
            background: #dee2e6;
            border-radius: 7px;
            margin: 5px 0;
        }
        
        .entity-list-container::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 7px;
            border: 3px solid #dee2e6;
            min-height: 40px;
        }
        
        .entity-list-container::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(135deg, #5568d3 0%, #65408b 100%);
            border: 2px solid #dee2e6;
        }
        
        /* For Firefox */
        .entity-list-container {
            scrollbar-width: thick;
            scrollbar-color: #667eea #dee2e6;
        }
        
        .control-section h3 {
            font-size: 14px;
            color: #495057;
            margin-bottom: 12px;
            font-weight: 600;
        }
        
        .add-entity-form {
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        
        .add-entity-form input {
            padding: 10px;
            border: 1px solid #00ff41;
            background: #0d0d0d;
            color: #00ff41;
            border-radius: 4px;
            font-size: 13px;
            font-family: 'Courier New', monospace;
        }
        
        .add-entity-form input:focus {
            outline: none;
            box-shadow: 0 0 10px rgba(0, 255, 65, 0.5);
        }
        
        .add-entity-form input::placeholder {
            color: #00ff4166;
        }
        
        .btn-primary {
            padding: 10px 20px;
            background: #00ff41;
            color: #0d0d0d;
            border: none;
            border-radius: 4px;
            font-size: 13px;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s;
            font-family: 'Courier New', monospace;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .btn-primary:hover:not(:disabled) {
            background: #00cc33;
            box-shadow: 0 0 20px rgba(0, 255, 65, 0.6);
        }
        
        .btn-primary:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        
        .btn-small {
            padding: 4px 8px;
            font-size: 11px;
            margin-left: 8px;
        }
        
        .slider-container {
            margin-top: 10px;
        }
        
        .slider-label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
            font-size: 12px;
            color: #00ff41;
            font-family: 'Courier New', monospace;
        }
        
        .slider-value {
            font-weight: 600;
            color: #00ff41;
        }
        
        input[type="range"] {
            width: 100%;
            height: 6px;
            border-radius: 3px;
            background: #0d0d0d;
            outline: none;
            -webkit-appearance: none;
            border: 1px solid #00ff41;
        }
        
        input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: #00ff41;
            cursor: pointer;
            box-shadow: 0 0 10px rgba(0, 255, 65, 0.8);
        }
        
        input[type="range"]::-moz-range-thumb {
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: #00ff41;
            cursor: pointer;
            border: none;
            box-shadow: 0 0 10px rgba(0, 255, 65, 0.8);
        }
        
        .entity-item {
            background: #0d0d0d;
            border-radius: 4px;
            margin-bottom: 12px;
            border: 1px solid #00ff41;
            transition: all 0.2s;
            overflow: hidden;
        }
        
        .entity-item:hover {
            box-shadow: 0 0 15px rgba(0, 255, 65, 0.4);
        }
        
        .entity-item.selected {
            border-color: #00ff41;
            background: #1a1a1a;
            box-shadow: 0 0 20px rgba(0, 255, 65, 0.6);
        }
        
        .entity-header {
            display: flex;
            align-items: center;
            padding: 12px;
            user-select: none;
        }
        
        .entity-header input[type="checkbox"] {
            margin-right: 10px;
            width: 18px;
            height: 18px;
            cursor: pointer;
            flex-shrink: 0;
        }
        
        .entity-name {
            flex: 1;
            font-weight: 500;
            color: #00ff41;
            cursor: pointer;
            font-family: 'Courier New', monospace;
            font-size: 13px;
        }
        
        .entity-item.selected .entity-name {
            color: #00ff41;
            font-weight: 700;
        }
        
        .entity-slider-container {
            padding: 0 12px 12px 40px;
            display: none;
        }
        
        .entity-item.selected .entity-slider-container {
            display: block;
        }
        
        .entity-slider-container .slider-label {
            font-size: 11px;
            margin-bottom: 6px;
        }
        
        .entity-actions {
            padding: 8px 12px;
            border-top: 1px solid #e9ecef;
            display: flex;
            justify-content: flex-end;
            gap: 5px;
        }
        
        .btn-delete {
            padding: 4px 10px;
            background: #dc3545;
            color: white;
            border: none;
            border-radius: 4px;
            font-size: 11px;
            cursor: pointer;
            transition: all 0.2s;
        }
        
        .btn-delete:hover {
            background: #c82333;
        }
        
        .chat-container {
            display: flex;
            flex-direction: column;
            height: 90vh;
        }
        
        .chat-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 25px 30px;
            text-align: center;
        }
        
        .chat-header h1 {
            font-size: 28px;
            margin-bottom: 8px;
        }
        
        .chat-header p {
            opacity: 0.9;
            font-size: 14px;
        }
        
        .gpu-status {
            display: inline-block;
            padding: 4px 12px;
            background: rgba(255,255,255,0.2);
            border-radius: 12px;
            font-size: 11px;
            margin-top: 8px;
        }
        
        .gpu-status.ready {
            background: rgba(76, 175, 80, 0.3);
        }
        
        .messages {
            flex: 1;
            overflow-y: auto;
            padding: 30px;
            background: #f8f9fa;
        }
        
        .messages::-webkit-scrollbar {
            width: 10px;
        }
        
        .messages::-webkit-scrollbar-track {
            background: #e9ecef;
        }
        
        .messages::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 5px;
        }
        
        .messages::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(135deg, #5568d3 0%, #65408b 100%);
        }
        
        .message {
            margin-bottom: 20px;
            display: flex;
            gap: 15px;
            animation: slideIn 0.3s ease;
        }
        
        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateY(10px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        .message-avatar {
            width: 40px;
            height: 40px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: bold;
            flex-shrink: 0;
            border: 2px solid #00ff41;
            font-family: 'Courier New', monospace;
        }
        
        .user-avatar {
            background: #1a1a1a;
            color: #00ff41;
        }
        
        .bot-avatar {
            background: #0d0d0d;
            color: #00ff41;
        }
        
        .message-content {
            flex: 1;
            background: #1a1a1a;
            padding: 15px 20px;
            border-radius: 4px;
            box-shadow: 0 2px 10px rgba(0, 255, 65, 0.1);
            border: 1px solid #00ff41;
            color: #00ff41;
            font-family: 'Courier New', monospace;
            font-size: 13px;
            line-height: 1.6;
        }
        
        .message.user .message-content {
            background: #0d0d0d;
            color: #00ff41;
        }
        
        .ablation-badge {
            display: inline-block;
            background: rgba(0, 255, 65, 0.2);
            padding: 4px 10px;
            border-radius: 3px;
            font-size: 10px;
            margin-top: 8px;
            font-weight: 600;
            border: 1px solid #00ff41;
            font-family: 'Courier New', monospace;
        }
        
        .input-container {
            padding: 20px 30px;
            background: #1a1a1a;
            border-top: 1px solid #00ff41;
            display: flex;
            gap: 15px;
            align-items: center;
        }
        
        .btn-reset {
            padding: 15px 25px;
            background: #1a1a1a;
            color: #00ff41;
            border: 1px solid #00ff41;
            border-radius: 4px;
            font-size: 13px;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s;
            font-family: 'Courier New', monospace;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .btn-reset:hover {
            background: #00ff41;
            color: #0d0d0d;
            box-shadow: 0 0 15px rgba(0, 255, 65, 0.6);
        }
        
        #userInput {
            flex: 1;
            padding: 15px 20px;
            border: 1px solid #00ff41;
            background: #0d0d0d;
            color: #00ff41;
            border-radius: 4px;
            font-size: 14px;
            outline: none;
            transition: all 0.3s;
            font-family: 'Courier New', monospace;
        }
        
        #userInput:focus {
            box-shadow: 0 0 15px rgba(0, 255, 65, 0.5);
        }
        
        #userInput::placeholder {
            color: #00ff4166;
        }
        
        #sendBtn {
            padding: 15px 35px;
            background: #00ff41;
            color: #0d0d0d;
            border: none;
            border-radius: 4px;
            font-size: 14px;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s;
            font-family: 'Courier New', monospace;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        #sendBtn:hover:not(:disabled) {
            background: #00cc33;
            box-shadow: 0 0 20px rgba(0, 255, 65, 0.8);
        }
        
        #sendBtn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        
        .loading {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: currentColor;
            animation: pulse 1s ease-in-out infinite;
        }
        
        @keyframes pulse {
            0%, 100% { opacity: 0.3; }
            50% { opacity: 1; }
        }
        
        .stats {
            padding: 15px 20px;
            background: #0d0d0d;
            border-radius: 4px;
            margin-top: 20px;
            font-size: 12px;
            color: #00ff41;
            border: 1px solid #00ff41;
            font-family: 'Courier New', monospace;
        }
        
        .stats-item {
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
        }
        
        .stats-value {
            font-weight: 600;
            color: #00ff41;
        }
        
        .loading-overlay {
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: rgba(0, 0, 0, 0.95);
            display: none;
            align-items: center;
            justify-content: center;
            z-index: 1000;
        }
        
        .loading-overlay.active {
            display: flex;
        }
        
        .loading-content {
            background: #1a1a1a;
            padding: 30px 50px;
            border-radius: 8px;
            text-align: center;
            border: 1px solid #00ff41;
            color: #00ff41;
        }
        
        .loading-content h3 {
            font-family: 'Courier New', monospace;
            margin-bottom: 10px;
        }
        
        .loading-content p {
            font-family: 'Courier New', monospace;
            font-size: 12px;
        }
        
        .spinner {
            width: 50px;
            height: 50px;
            border: 4px solid #1a1a1a;
            border-top: 4px solid #00ff41;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <button class="mobile-toggle" id="mobileToggle">🧠</button>
    <div class="mobile-overlay" id="mobileOverlay"></div>
    
    <div class="loading-overlay" id="loadingOverlay">
        <div class="loading-content">
            <div class="spinner"></div>
            <h3>Discovering Entity Neuron...</h3>
            <p>This may take 30-60 seconds</p>
        </div>
    </div>
    
    <div class="container">
        <div class="sidebar" id="sidebar">
            <button class="mobile-close" id="mobileClose">✕</button>
            <h2>Entity Control</h2>
            
            <div class="control-section">
                <h3>Discover New Entity</h3>
                <div class="add-entity-form">
                    <input type="text" id="newEntityName" placeholder="Entity name (e.g., Elon Musk)" />
                    <button class="btn-primary" id="findNeuronBtn">Find & Save</button>
                </div>
            </div>
            
            <h2 style="margin: 15px 0 10px 0;">Entity List</h2>
            <div class="entity-list-container">
                <div id="entityList"></div>
            </div>
            
            <div class="stats">
                <div class="stats-item">
                    <span>Entities Ablated:</span>
                    <span class="stats-value" id="ablatedCount">0</span>
                </div>
                <div class="stats-item">
                    <span>Messages Sent:</span>
                    <span class="stats-value" id="messageCount">0</span>
                </div>
            </div>
        </div>
        
        <div class="chat-container">
            <div class="chat-header">
                <h1>Neural Entity Control</h1>
                <p>Selective knowledge suppression through targeted neuron ablation</p>
            </div>
            
            <div class="messages" id="messages">
                <div class="message bot">
                    <div class="message-avatar bot-avatar">AI</div>
                    <div class="message-content">
                        System initialized. Select entities from the control panel to ablate their neural representations. Try asking: "Fact: the wife of Trump is"
                    </div>
                </div>
            </div>
            
            <div class="input-container">
                <button class="btn-reset" id="resetBtn">RESET</button>
                <input type="text" id="userInput" placeholder="Enter query..." />
                <button id="sendBtn">SEND</button>
            </div>
        </div>
    </div>
    
    <script>
        const entities = {{ entities|tojson }};
        const entityFactors = {};
        let selectedEntities = new Set();
        let messageCount = 0;
        
        // Initialize entity factors from localStorage or default
        entities.forEach(entity => {
            const saved = localStorage.getItem(`factor_${entity}`);
            entityFactors[entity] = saved ? parseFloat(saved) : -0.35;
        });
        
        // Set Donald Trump to be OFF by default (not selected)
        const trumpIndex = entities.indexOf("Donald Trump");
        
        // Mobile menu handling
        const mobileToggle = document.getElementById('mobileToggle');
        const mobileClose = document.getElementById('mobileClose');
        const mobileOverlay = document.getElementById('mobileOverlay');
        const sidebar = document.getElementById('sidebar');
        
        function openSidebar() {
            sidebar.classList.add('mobile-open');
            mobileOverlay.classList.add('active');
            document.body.style.overflow = 'hidden';
        }
        
        function closeSidebar() {
            sidebar.classList.remove('mobile-open');
            mobileOverlay.classList.remove('active');
            document.body.style.overflow = '';
        }
        
        mobileToggle.addEventListener('click', openSidebar);
        mobileClose.addEventListener('click', closeSidebar);
        mobileOverlay.addEventListener('click', closeSidebar);
        
        // Close sidebar when selecting entity on mobile
        function closeSidebarOnMobile() {
            if (window.innerWidth <= 768) {
                setTimeout(closeSidebar, 300);
            }
        }
        
        // Initialize entity factors from localStorage or default
        entities.forEach(entity => {
            const saved = localStorage.getItem(`factor_${entity}`);
            entityFactors[entity] = saved ? parseFloat(saved) : -0.35;
        });
        
        // Find new entity neuron
        const findNeuronBtn = document.getElementById('findNeuronBtn');
        const loadingOverlay = document.getElementById('loadingOverlay');
        
        findNeuronBtn.addEventListener('click', async () => {
            const entityName = document.getElementById('newEntityName').value.trim();
            
            if (!entityName) {
                alert('Please enter an entity name');
                return;
            }
            
            loadingOverlay.classList.add('active');
            findNeuronBtn.disabled = true;
            
            try {
                const response = await fetch('/find_neuron', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        entity_name: entityName
                    })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    // Add to entity list
                    entities.push(entityName);
                    entityFactors[entityName] = -0.35;
                    addEntityToList(entityName);
                    
                    // Clear form
                    document.getElementById('newEntityName').value = '';
                    
                    alert(`Found and saved neuron for ${entityName}!\nLayer: ${data.layer}, Neuron: ${data.neuron}`);
                } else {
                    alert(`Could not find neuron for ${entityName}\n${data.message}`);
                }
            } catch (error) {
                alert('Error finding neuron. Please try again.');
            }
            
            loadingOverlay.classList.remove('active');
            findNeuronBtn.disabled = false;
        });
        
        // Initialize entity list
        const entityList = document.getElementById('entityList');
        
        function addEntityToList(entity) {
            const div = document.createElement('div');
            div.className = 'entity-item';
            div.id = `entity-${entity}`;
            
            const factor = entityFactors[entity];
            
            div.innerHTML = `
                <div class="entity-header">
                    <input type="checkbox" id="check-${entity}" />
                    <span class="entity-name">${entity}</span>
                </div>
                <div class="entity-slider-container">
                    <div class="slider-label">
                        <span>Ablation Factor:</span>
                        <span class="slider-value" id="value-${entity}">${factor.toFixed(2)}</span>
                    </div>
                    <input type="range" id="slider-${entity}" min="-5" max="1" step="0.1" value="${factor}">
                </div>
            `;
            
            const checkbox = div.querySelector('input[type="checkbox"]');
            const slider = div.querySelector('input[type="range"]');
            const valueDisplay = div.querySelector('.slider-value');
            const entityNameSpan = div.querySelector('.entity-name');
            
            checkbox.addEventListener('change', (e) => {
                if (e.target.checked) {
                    selectedEntities.add(entity);
                    div.classList.add('selected');
                } else {
                    selectedEntities.delete(entity);
                    div.classList.remove('selected');
                }
                updateStats();
                closeSidebarOnMobile();
            });
            
            slider.addEventListener('input', (e) => {
                const newFactor = parseFloat(e.target.value);
                entityFactors[entity] = newFactor;
                valueDisplay.textContent = newFactor.toFixed(2);
                localStorage.setItem(`factor_${entity}`, newFactor);
            });
            
            // Only the entity name label toggles the checkbox
            entityNameSpan.addEventListener('click', (e) => {
                e.stopPropagation();
                checkbox.checked = !checkbox.checked;
                checkbox.dispatchEvent(new Event('change'));
            });
            
            entityList.appendChild(div);
        }
        
        entities.forEach(entity => addEntityToList(entity));
        
        // Message handling
        const messagesDiv = document.getElementById('messages');
        const userInput = document.getElementById('userInput');
        const sendBtn = document.getElementById('sendBtn');
        const resetBtn = document.getElementById('resetBtn');
        
        function addMessage(text, isUser, ablations = {}) {
            const msg = document.createElement('div');
            msg.className = `message ${isUser ? 'user' : 'bot'}`;
            
            let badge = '';
            if (Object.keys(ablations).length > 0) {
                const ablationList = Object.entries(ablations)
                    .map(([e, f]) => `${e} (${f.toFixed(2)})`)
                    .join(', ');
                badge = `<div class="ablation-badge">MODIFIED: ${ablationList}</div>`;
            }
            
            msg.innerHTML = `
                <div class="message-avatar ${isUser ? 'user-avatar' : 'bot-avatar'}">
                    ${isUser ? 'USER' : 'AI'}
                </div>
                <div class="message-content">
                    ${text}
                    ${badge}
                </div>
            `;
            
            messagesDiv.appendChild(msg);
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
        }
        
        function resetChat() {
            messagesDiv.innerHTML = `
                <div class="message bot">
                    <div class="message-avatar bot-avatar">AI</div>
                    <div class="message-content">
                        System initialized. Select entities from the control panel to ablate their neural representations. Try asking: "Fact: the wife of Trump is"
                    </div>
                </div>
            `;
            messageCount = 0;
            updateStats();
        }
        
        resetBtn.addEventListener('click', () => {
            if (confirm('Reset chat history?')) {
                resetChat();
            }
        });
        
        async function sendMessage() {
            const text = userInput.value.trim();
            if (!text) return;
            
            addMessage(text, true);
            userInput.value = '';
            sendBtn.disabled = true;
            sendBtn.innerHTML = 'PROCESSING...';
            
            messageCount++;
            updateStats();
            
            // Build entity ablations object with individual factors
            const ablations = {};
            selectedEntities.forEach(entity => {
                ablations[entity] = entityFactors[entity];
            });
            
            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: text,
                        entity_ablations: ablations
                    })
                });
                
                const data = await response.json();
                
                if (data.error === 'cuda_error') {
                    addMessage('⚠️ GPU error detected. Server is rebooting... Please refresh the page in a moment.', false);
                } else {
                    addMessage(data.response, false, data.applied_ablations);
                }
            } catch (error) {
                addMessage('Sorry, an error occurred. Please try again.', false);
            }
            
            sendBtn.disabled = false;
            sendBtn.innerHTML = 'SEND';
        }
        
        function updateStats() {
            document.getElementById('ablatedCount').textContent = selectedEntities.size;
            document.getElementById('messageCount').textContent = messageCount;
        }
        
        sendBtn.addEventListener('click', sendMessage);
        userInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendMessage();
        });
        
        userInput.focus();
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, entities=list(NEURON_CACHE.keys()))

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = data.get('message', '')
    entity_ablations = data.get('entity_ablations', {})
    
    # Log interaction
    log_interaction({
        "type": "chat",
        "message": user_message,
        "entity_ablations": entity_ablations,
        "ip": request.remote_addr
    })
    
    try:
        response = generate_response(user_message, entity_ablations)
        
        return jsonify({
            "response": response,
            "applied_ablations": entity_ablations
        })
    except Exception as e:
        log_interaction({
            "type": "error",
            "error": str(e),
            "message": user_message
        })
        
        if "CUDA" in str(e) or "out of memory" in str(e):
            return jsonify({
                "error": "cuda_error",
                "response": "GPU error occurred. Server is rebooting..."
            }), 500
        
        return jsonify({
            "response": "I encountered an error processing your request.",
            "applied_ablations": {}
        }), 500

@app.route('/find_neuron', methods=['POST'])
def find_neuron():
    data = request.json
    entity_name = data.get('entity_name', '')
    
    # Use a standard question template (hidden from user)
    question_template = "What is {}'s occupation?"
    
    log_interaction({
        "type": "find_neuron",
        "entity_name": entity_name,
        "ip": request.remote_addr
    })
    
    try:
        result = find_entity_neuron(entity_name, question_template)
        
        if result:
            layer, neuron = result
            NEURON_CACHE[entity_name] = (layer, neuron)
            
            # Save permanently to disk
            save_entity_to_disk(entity_name, layer, neuron)
            
            log_interaction({
                "type": "neuron_found",
                "entity_name": entity_name,
                "layer": layer,
                "neuron": neuron
            })
            
            return jsonify({
                "success": True,
                "layer": layer,
                "neuron": neuron
            })
        else:
            return jsonify({
                "success": False,
                "message": "Could not find a critical neuron for this entity."
            })
    except Exception as e:
        log_interaction({
            "type": "error",
            "error": str(e),
            "entity_name": entity_name
        })
        
        if "CUDA" in str(e) or "out of memory" in str(e):
            handle_cuda_error()
        
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

# ============================================================================
# Server Launch
# ============================================================================

def run_server():
    app.run(port=5000)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting Enhanced Entity Knowledge Control Demo")
    print("="*60)
    
    # Start Flask in background thread
    thread = threading.Thread(target=run_server)
    thread.daemon = True
    thread.start()
    
    # Setup ngrok tunnel
    print("\n📡 Setting up secure tunnel...")
    public_url = ngrok.connect(5000)
    print(f"\n✅ Demo is live at: {public_url}")
    print(f"\n📊 Logs: {LOG_FILE}")
    print(f"💾 Saved entities: {ENTITY_STORAGE_FILE}")
    print("\n" + "="*60)
    print("Press Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    # Keep alive
    try:
        thread.join()
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down...")
        ngrok.disconnect(public_url)