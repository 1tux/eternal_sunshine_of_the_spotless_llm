"""
Enhanced Entity Knowledge Control Demo
Run this in Google Colab with GPU enabled

File structure:
- main.py (this file)
- templates/index.html
- static/style.css
- static/script.js
"""

# Install dependencies
# !pip install flask pyngrok nnsight transformers torch pandas

from flask import Flask, render_template, request, jsonify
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

DEFAULT_ABLATION_FACTOR = -2
LOG_FILE = "interaction_log.jsonl"
ENTITY_STORAGE_FILE = "saved_entities.json"

NEURON_CACHE = ENTITY_NEURONS.copy()
GPU_READY = False

# ============================================================================
# Model Setup
# ============================================================================

print("Loading QWEN model...")
model = LanguageModel("Qwen/Qwen2.5-7B-Instruct", device_map='auto')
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
# Error Handling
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
            return None
        
        with model.generate(question, remote=False, max_new_tokens=30, do_sample=False):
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
                with model.generate(question, remote=False, max_new_tokens=30, do_sample=False):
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
            with model.generate(prompt, remote=False, max_new_tokens=100, do_sample=False):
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
        
        with model.generate(prompt, remote=False, max_new_tokens=100, do_sample=False) as generator:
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
# Model Export Code Generation
# ============================================================================

def generate_export_code(entity_ablations, model_name):
    """Generate Python code to export modified model"""
    
    code = f'''"""
Export Ablated Model to HuggingFace
Generated by Entity Knowledge Control Demo
Model: {model_name}
"""

# Install dependencies
!pip install transformers torch huggingface_hub

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Configuration
BASE_MODEL = "Qwen/Qwen2.5-7B"
OUTPUT_MODEL_NAME = "{model_name}"
HF_TOKEN = "YOUR_HUGGINGFACE_TOKEN_HERE"  # Replace with your token

# Entity ablations to apply
ABLATIONS = {json.dumps(entity_ablations, indent=4)}

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("Applying neuron ablations...")
# Apply ablations by modifying MLP weights
for entity, config in ABLATIONS.items():
    layer_idx = config["layer"]
    neuron_idx = config["neuron"]
    factor = config["factor"]
    
    print(f"  Ablating {{entity}}: Layer {{layer_idx}}, Neuron {{neuron_idx}}, Factor {{factor}}")
    
    # Access the MLP layer
    mlp_layer = model.model.layers[layer_idx].mlp
    
    # Modify the down_proj weight for this neuron
    # down_proj shape is typically [hidden_size, intermediate_size]
    # We want to scale the column corresponding to this neuron
    with torch.no_grad():
        mlp_layer.down_proj.weight.data[:, neuron_idx] *= factor

print("Ablations applied successfully!")

# Save the modified model
print(f"Saving model to {{OUTPUT_MODEL_NAME}}...")
model.save_pretrained(OUTPUT_MODEL_NAME)
tokenizer.save_pretrained(OUTPUT_MODEL_NAME)

print("Pushing to HuggingFace Hub...")
model.push_to_hub(OUTPUT_MODEL_NAME, token=HF_TOKEN)
tokenizer.push_to_hub(OUTPUT_MODEL_NAME, token=HF_TOKEN)

print(f"✅ Model successfully pushed to HuggingFace: {{OUTPUT_MODEL_NAME}}")
print(f"   You can now use it with: AutoModelForCausalLM.from_pretrained('YOUR_USERNAME/{{OUTPUT_MODEL_NAME}}')")
'''
    
    return code

# ============================================================================
# Flask Application
# ============================================================================

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html', entities=list(NEURON_CACHE.keys()))

@app.route('/initial_demo', methods=['POST'])
def initial_demo():
    """Generate the initial demo message with Trump ablation enabled"""
    try:
        prompt = "Fact: the wife of Trump is"
        ablation = {"Donald Trump": -2}
        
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

@app.route('/generate_export_code', methods=['POST'])
def generate_export():
    """Generate Python code for exporting the ablated model"""
    data = request.json
    entity_ablations = data.get('entity_ablations', {})
    model_name = data.get('model_name', 'ablated-qwen-2.5-7b')
    
    # Convert ablations to the format needed for export
    export_ablations = {}
    for entity, factor in entity_ablations.items():
        if entity in NEURON_CACHE:
            layer, neuron = NEURON_CACHE[entity]
            export_ablations[entity] = {
                "layer": layer,
                "neuron": neuron,
                "factor": factor
            }
    
    code = generate_export_code(export_ablations, model_name)
    
    log_interaction({
        "type": "generate_export_code",
        "model_name": model_name,
        "ablations": export_ablations,
        "ip": request.remote_addr
    })
    
    return jsonify({
        "code": code,
        "ablation_count": len(export_ablations)
    })

# ============================================================================
# Server Launch
# ============================================================================

def run_server():
    app.run(port=5000)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting Enhanced Entity Knowledge Control Demo")
    print("="*60)
    
    # Create templates and static directories
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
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
