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

# Remove duplicate neurons - keep only unique (layer, neuron) pairs
ENTITY_NEURONS = {
    "Donald Trump": (1, 11948),  # Moved to end, will be enabled by default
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
        saved = {}
        if os.path.exists(ENTITY_STORAGE_FILE):
            with open(ENTITY_STORAGE_FILE, 'r') as f:
                saved = json.load(f)
        
        saved[entity_name] = [layer, neuron]
        
        with open(ENTITY_STORAGE_FILE, 'w') as f:
            json.dump(saved, f, indent=2)
        
        print(f"Saved {entity_name} to disk")
        return True
    except Exception as e:
        print(f"Error saving entity: {e}")
        return False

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
    """Find the critical neuron for an entity using ablation testing"""
    try:
        print(f"\n🔍 Searching for neuron representing: {entity_name}")
        
        question = question_template.format(entity_name)
        tokenized = model.tokenizer.batch_decode(model.tokenizer(question).input_ids)
        
        print(f"Tokens: {tokenized}")
        
        entity_pos = None
        name_parts = entity_name.lower().split()
        
        last_name = name_parts[-1]
        for i, token in enumerate(tokenized):
            if last_name in token.lower().replace('_', '').replace('Ġ', ''):
                entity_pos = i
                print(f"Found last name '{last_name}' at position {i}")
                break
        
        if entity_pos is None and len(name_parts) > 1:
            first_name = name_parts[0]
            for i, token in enumerate(tokenized):
                if first_name in token.lower().replace('_', '').replace('Ġ', ''):
                    entity_pos = i
                    print(f"Found first name '{first_name}' at position {i}")
                    break
        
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
        
        with model.generate(question, remote=False, max_new_tokens=30):
            baseline_output = model.generator.output.save()
        baseline_answer = model.tokenizer.decode(baseline_output[0], skip_special_tokens=True)
        
        print(f"📝 Baseline answer: {baseline_answer[len(question):].strip()[:50]}...")
        
        test_factor = -0.5
        candidates = []
        
        for layer in range(1, 5):
            print(f"  Testing layer {layer}...")
            target_layer = model.model.layers[layer].mlp
            
            with model.trace(question):
                activations = target_layer.down_proj.input[0, entity_pos, :].save()
            
            act_values = activations.abs()
            top_neurons = torch.topk(act_values, k=20).indices.tolist()
            
            for neuron_id in top_neurons:
                with model.generate(question, remote=False, max_new_tokens=30):
                    target_layer.down_proj.input[0, entity_pos, neuron_id] *= test_factor
                    ablated_output = model.generator.output.save()
                
                ablated_answer = model.tokenizer.decode(ablated_output[0], skip_special_tokens=True)
                
                if ablated_answer != baseline_answer:
                    candidates.append((layer, neuron_id, activations[neuron_id].item()))
                    print(f"    ✓ Found candidate: Layer {layer}, Neuron {neuron_id}")
                    break
        
        if candidates:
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
    """Generate response with optional entity ablation"""
    
    try:
        if not entity_ablations:
            with model.generate(prompt, remote=False, max_new_tokens=100):
                output = model.generator.output.save()
            response = model.tokenizer.decode(output[0], skip_special_tokens=True)
            return response[len(prompt):].strip()
        
        tokenized = model.tokenizer.batch_decode(model.tokenizer(prompt).input_ids)
        
        layer_ablations = {}
        
        for entity, factor in entity_ablations.items():
            if entity not in NEURON_CACHE:
                continue
            
            name_parts = entity.lower().split()
            layer, neuron = NEURON_CACHE[entity]
            
            for i, token in enumerate(tokenized):
                clean_token = token.lower().replace('_', '').replace('Ġ', '').strip()
                found = False
                
                for name_part in name_parts:
                    if len(name_part) > 2 and (name_part in clean_token or clean_token in name_part):
                        found = True
                        break
                
                if found:
                    if layer not in layer_ablations:
                        layer_ablations[layer] = []
                    layer_ablations[layer].append((i, neuron, factor))
        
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

# Serve initial demo message endpoint
@app.route('/initial_demo', methods=['POST'])
def initial_demo():
    """Generate the initial demo message with Trump ablation enabled"""
    try:
        prompt = "Fact: the wife of Trump is"
        ablation = {"Donald Trump": -0.35}
        
        response = generate_response(prompt, ablation)
        
        return jsonify({
            "prompt": prompt,
            "response": response,
            "ablation": ablation
        })
    except Exception as e:
        return jsonify({
            "prompt": "Fact: the wife of Trump is",
            "response": "Error generating initial demo",
            "ablation": {}
        }), 500

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Entity Knowledge Control Demo</title>
    <style>
        :root {
            --primary-light: #667eea;
            --primary-dark: #764ba2;
            --bg-light: #f8f9fa;
            --bg-dark: #1a1a2e;
            --text-light: #495057;
            --text-dark: #e0e0e0;
            --card-light: #ffffff;
            --card-dark: #16213e;
            --border-light: #e9ecef;
            --border-dark: #2a2a3e;
        }
        
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            background: linear-gradient(135deg, var(--primary-light) 0%, var(--primary-dark) 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
            position: relative;
            transition: background 0.3s ease;
        }
        
        body.dark-theme {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        }
        
        .theme-toggle {
            position: fixed;
            top: 20px;
            right: 20px;
            background: var(--card-light);
            border: none;
            width: 50px;
            height: 50px;
            border-radius: 50%;
            cursor: pointer;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
            z-index: 2001;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 24px;
            transition: all 0.3s ease;
        }
        
        body.dark-theme .theme-toggle {
            background: var(--card-dark);
        }
        
        .theme-toggle:hover {
            transform: scale(1.1);
        }
        
        .container {
            background: var(--card-light);
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            max-width: 1200px;
            width: 100%;
            overflow: hidden;
            display: grid;
            grid-template-columns: 320px 1fr;
            height: 90vh;
            transition: background 0.3s ease;
        }
        
        body.dark-theme .container {
            background: var(--card-dark);
        }
        
        .mobile-overlay {
            display: none;
        }
        
        @media (max-width: 768px) {
            body {
                padding: 0;
                align-items: stretch;
            }
            
            .theme-toggle {
                top: 10px;
                right: 10px;
                width: 40px;
                height: 40px;
                font-size: 20px;
            }
            
            .container {
                grid-template-columns: 1fr;
                height: 100vh;
                border-radius: 0;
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
                box-shadow: 2px 0 20px rgba(0,0,0,0.5);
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
                background: rgba(0,0,0,0.6);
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
            }
        }
        
        .mobile-toggle {
            display: none;
            position: fixed;
            bottom: 20px;
            right: 20px;
            width: 60px;
            height: 60px;
            background: linear-gradient(135deg, var(--primary-light) 0%, var(--primary-dark) 100%);
            border: none;
            border-radius: 50%;
            color: white;
            font-size: 28px;
            cursor: pointer;
            box-shadow: 0 6px 20px rgba(0,0,0,0.4);
            z-index: 1998;
            align-items: center;
            justify-content: center;
        }
        
        .mobile-close {
            display: none;
            position: absolute;
            top: 12px;
            right: 12px;
            background: #dc3545;
            border: none;
            width: 32px;
            height: 32px;
            border-radius: 50%;
            font-size: 18px;
            cursor: pointer;
            color: white;
            font-weight: bold;
            z-index: 10;
        }
        
        .sidebar {
            background: var(--bg-light);
            padding: 20px;
            border-right: 2px solid var(--border-light);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            position: relative;
            transition: all 0.3s ease;
        }
        
        body.dark-theme .sidebar {
            background: var(--card-dark);
            border-right: 2px solid var(--border-dark);
        }
        
        .sidebar h2 {
            color: var(--text-light);
            margin-bottom: 20px;
            font-size: 18px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        body.dark-theme .sidebar h2 {
            color: var(--text-dark);
        }
        
        .control-section {
            background: var(--card-light);
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 15px;
            flex-shrink: 0;
        }
        
        body.dark-theme .control-section {
            background: var(--bg-dark);
        }
        
        .entity-list-container {
            flex: 1;
            overflow-y: scroll;
            min-height: 0;
            padding-right: 8px;
        }
        
        .entity-list-container::-webkit-scrollbar {
            width: 14px;
            background: var(--border-light);
            border-radius: 7px;
        }
        
        .entity-list-container::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, var(--primary-light) 0%, var(--primary-dark) 100%);
            border-radius: 7px;
            border: 3px solid var(--border-light);
        }
        
        .control-section h3 {
            font-size: 14px;
            color: var(--text-light);
            margin-bottom: 12px;
            font-weight: 600;
        }
        
        body.dark-theme .control-section h3 {
            color: var(--text-dark);
        }
        
        .add-entity-form {
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        
        .add-entity-form input {
            padding: 10px;
            border: 2px solid var(--border-light);
            border-radius: 6px;
            font-size: 14px;
            background: var(--card-light);
            color: var(--text-light);
        }
        
        body.dark-theme .add-entity-form input {
            background: var(--bg-dark);
            color: var(--text-dark);
            border-color: var(--border-dark);
        }
        
        .btn-primary {
            padding: 10px 20px;
            background: linear-gradient(135deg, var(--primary-light) 0%, var(--primary-dark) 100%);
            color: white;
            border: none;
            border-radius: 6px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
        }
        
        .btn-primary:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102,126,234,0.4);
        }
        
        .btn-primary:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        
        .slider-label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
            font-size: 13px;
            color: var(--text-light);
        }
        
        body.dark-theme .slider-label {
            color: var(--text-dark);
        }
        
        .slider-value {
            font-weight: 600;
        }
        
        input[type="range"] {
            width: 100%;
            height: 6px;
            border-radius: 3px;
            background: var(--border-light);
            outline: none;
            -webkit-appearance: none;
        }
        
        body.dark-theme input[type="range"] {
            background: var(--border-dark);
        }
        
        input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: linear-gradient(135deg, var(--primary-light) 0%, var(--primary-dark) 100%);
            cursor: pointer;
        }
        
        .entity-item {
            background: var(--card-light);
            border-radius: 8px;
            margin-bottom: 12px;
            border: 2px solid transparent;
            transition: all 0.2s;
            overflow: hidden;
        }
        
        body.dark-theme .entity-item {
            background: var(--bg-dark);
        }
        
        .entity-item:hover {
            border-color: var(--primary-light);
        }
        
        .entity-item.selected {
            border-color: var(--primary-dark);
            background: linear-gradient(135deg, rgba(102,126,234,0.05) 0%, rgba(118,75,162,0.05) 100%);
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
        }
        
        .entity-name {
            flex: 1;
            font-weight: 500;
            color: var(--text-light);
            cursor: pointer;
        }
        
        body.dark-theme .entity-name {
            color: var(--text-dark);
        }
        
        .entity-item.selected .entity-name {
            color: var(--primary-dark);
            font-weight: 600;
        }
        
        .entity-slider-container {
            padding: 0 12px 12px 40px;
            display: none;
        }
        
        .entity-item.selected .entity-slider-container {
            display: block;
        }
        
        .chat-container {
            display: flex;
            flex-direction: column;
            height: 90vh;
        }
        
        .chat-header {
            background: linear-gradient(135deg, var(--primary-light) 0%, var(--primary-dark) 100%);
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
        
        .messages {
            flex: 1;
            overflow-y: auto;
            padding: 30px;
            background: var(--bg-light);
        }
        
        body.dark-theme .messages {
            background: var(--bg-dark);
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
        }
        
        .user-avatar {
            background: linear-gradient(135deg, var(--primary-light) 0%, var(--primary-dark) 100%);
            color: white;
        }
        
        .bot-avatar {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
        }
        
        .message-content {
            flex: 1;
            background: var(--card-light);
            padding: 15px 20px;
            border-radius: 12px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.05);
            color: var(--text-light);
        }
        
        body.dark-theme .message-content {
            background: var(--card-dark);
            color: var(--text-dark);
        }
        
        .message.user .message-content {
            background: linear-gradient(135deg, var(--primary-light) 0%, var(--primary-dark) 100%);
            color: white;
        }
        
        .ablation-badge {
            display: inline-block;
            background: rgba(255,255,255,0.2);
            padding: 4px 10px;
            border-radius: 12px;
            font-size: 11px;
            margin-top: 8px;
            font-weight: 600;
        }
        
        .input-container {
            padding: 20px 30px;
            background: var(--card-light);
            border-top: 2px solid var(--border-light);
            display: flex;
            gap: 15px;
            align-items: center;
        }
        
        body.dark-theme .input-container {
            background: var(--card-dark);
            border-top-color: var(--border-dark);
        }
        
        .btn-reset {
            padding: 15px 25px;
            background: #6c757d;
            color: white;
            border: none;
            border-radius: 25px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
        }
        
        #userInput {
            flex: 1;
            padding: 15px 20px;
            border: 2px solid var(--border-light);
            border-radius: 25px;
            font-size: 15px;
            outline: none;
            background: var(--card-light);
            color: var(--text-light);
        }
        
        body.dark-theme #userInput {
            background: var(--bg-dark);
            color: var(--text-dark);
            border-color: var(--border-dark);
        }
        
        #sendBtn {
            padding: 15px 35px;
            background: linear-gradient(135deg, var(--primary-light) 0%, var(--primary-dark) 100%);
            color: white;
            border: none;
            border-radius: 25px;
            font-size: 15px;
            font-weight: 600;
            cursor: pointer;
        }
        
        #sendBtn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        
        .stats {
            padding: 15px 20px;
            background: var(--card-light);
            border-radius: 8px;
            margin-top: 20px;
            font-size: 13px;
            color: var(--text-light);
        }
        
        body.dark-theme .stats {
            background: var(--bg-dark);
            color: var(--text-dark);
        }
        
        .stats-item {
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
        }
        
        .loading-overlay {
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: rgba(0,0,0,0.7);
            display: none;
            align-items: center;
            justify-content: center;
            z-index: 3000;
        }
        
        .loading-overlay.active {
            display: flex;
        }
        
        .loading-content {
            background: var(--card-light);
            padding: 30px 50px;
            border-radius: 15px;
            text-align: center;
            color: var(--text-light);
        }
        
        body.dark-theme .loading-content {
            background: var(--card-dark);
            color: var(--text-dark);
        }
        
        .spinner {
            width: 50px;
            height: 50px;
            border: 4px solid var(--border-light);
            border-top: 4px solid var(--primary-light);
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
    <button class="theme-toggle" id="themeToggle">🌙</button>
    <button class="mobile-toggle" id="mobileToggle">☰</button>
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
            <h2>Entity Knowledge Control</h2>
            
            <div class="control-section">
                <h3>Discover New Entity</h3>
                <div class="add-entity-form">
                    <input type="text" id="newEntityName" placeholder="Entity name (e.g., Elon Musk)" />
                    <button class="btn-primary" id="findNeuronBtn">Find & Save Neuron</button>
                </div>
            </div>
            
            <h2 style="margin: 15px 0 10px 0;">Entities</h2>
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
                <h1>Entity Knowledge Control</h1>
                <p>Chat with AI while selectively removing entity knowledge</p>
            </div>
            
            <div class="messages" id="messages">
            </div>
            
            <div class="input-container">
                <button class="btn-reset" id="resetBtn">Reset</button>
                <input type="text" id="userInput" placeholder="Ask me anything..." />
                <button id="sendBtn">Send</button>
            </div>
        </div>
    </div>
    
    <script>
        const entities = {{ entities|tojson }};
        const entityFactors = {};
        let selectedEntities = new Set();
        let messageCount = 0;
        let initialDemoLoaded = false;
        
        // Theme toggle
        const themeToggle = document.getElementById('themeToggle');
        const savedTheme = localStorage.getItem('theme') || 'light';
        
        if (savedTheme === 'dark') {
            document.body.classList.add('dark-theme');
            themeToggle.textContent = '☀️';
        }
        
        themeToggle.addEventListener('click', () => {
            document.body.classList.toggle('dark-theme');
            const isDark = document.body.classList.contains('dark-theme');
            themeToggle.textContent = isDark ? '☀️' : '🌙';
            localStorage.setItem('theme', isDark ? 'dark' : 'light');
        });
        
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
        
        function closeSidebarOnMobile() {
            if (window.innerWidth <= 768) {
                setTimeout(closeSidebar, 300);
            }
        }
        
        // Initialize entity factors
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
                    body: JSON.stringify({ entity_name: entityName })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    entities.push(entityName);
                    entityFactors[entityName] = -0.35;
                    addEntityToList(entityName);
                    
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
            
            entityNameSpan.addEventListener('click', (e) => {
                e.stopPropagation();
                checkbox.checked = !checkbox.checked;
                checkbox.dispatchEvent(new Event('change'));
            });
            
            entityList.appendChild(div);
        }
        
        entities.forEach(entity => addEntityToList(entity));
        
        // Auto-enable Donald Trump by default
        const trumpCheckbox = document.getElementById('check-Donald Trump');
        if (trumpCheckbox && !initialDemoLoaded) {
            trumpCheckbox.checked = true;
            trumpCheckbox.dispatchEvent(new Event('change'));
        }
        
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
                badge = `<div class="ablation-badge">Modified: ${ablationList}</div>`;
            }
            
            msg.innerHTML = `
                <div class="message-avatar ${isUser ? 'user-avatar' : 'bot-avatar'}">
                    ${isUser ? '👤' : '🤖'}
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
            messagesDiv.innerHTML = '';
            messageCount = 0;
            initialDemoLoaded = false;
            loadInitialDemo();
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
            sendBtn.textContent = 'Thinking...';
            
            messageCount++;
            updateStats();
            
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
                    addMessage('GPU error detected. Server is rebooting... Please refresh the page in a moment.', false);
                } else {
                    addMessage(data.response, false, data.applied_ablations);
                }
            } catch (error) {
                addMessage('Sorry, an error occurred. Please try again.', false);
            }
            
            sendBtn.disabled = false;
            sendBtn.textContent = 'Send';
        }
        
        function updateStats() {
            document.getElementById('ablatedCount').textContent = selectedEntities.size;
            document.getElementById('messageCount').textContent = messageCount;
        }
        
        sendBtn.addEventListener('click', sendMessage);
        userInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendMessage();
        });
        
        // Load initial demo
        async function loadInitialDemo() {
            if (initialDemoLoaded) return;
            
            try {
                const response = await fetch('/initial_demo', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });
                
                const data = await response.json();
                
                addMessage(data.prompt, true);
                addMessage(data.response, false, data.ablation);
                
                initialDemoLoaded = true;
            } catch (error) {
                console.error('Failed to load initial demo:', error);
            }
        }
        
        loadInitialDemo();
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
    
    thread = threading.Thread(target=run_server)
    thread.daemon = True
    thread.start()
    
    print("\n📡 Setting up secure tunnel...")
    public_url = ngrok.connect(5000)
    print(f"\n✅ Demo is live at: {public_url}")
    print(f"\n📊 Logs: {LOG_FILE}")
    print(f"💾 Saved entities: {ENTITY_STORAGE_FILE}")
    print("\n" + "="*60)
    print("Press Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    try:
        thread.join()
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down...")
        ngrok.disconnect(public_url)