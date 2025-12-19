arl Linnaeus": (2, 18724),
    "James Cook": (4, 8389),
    "Chris Jericho": (3, 8819),
    "Brian Eno": (2, 13436),
    "Ed Sullivan": (3, 16678),
    "Ted Williams": (1, 13424),
    "Glenn Gould": (4, 18183),
}

DEFAULT_ABLATION_FACTOR = -0.35
LOG_FILE = "interaction_log.jsonl"

# For on-the-fly neuron discovery
NEURON_CACHE = ENTITY_NEURONS.copy()

# ============================================================================
# Model Setup
# ============================================================================

print("Loading QWEN model...")
model = LanguageModel("Qwen/Qwen2.5-7B", device_map='cuda')
model.generation_config.pad_token_id = model.tokenizer.pad_token_id
print("Model loaded successfully!")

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
# Neuron Discovery Functions
# ============================================================================

def find_entity_neuron(entity_name, question_template="What is {}'s occupation?"):
    """
    Find the critical neuron for an entity using ablation testing
    Returns (layer, neuron_id) or None if not found
    """"
Entity Knowledge Control Demo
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
    "C""
    print(f"\n🔍 Searching for neuron representing: {entity_name}")
    
    question = question_template.format(entity_name)
    tokenized = model.tokenizer.batch_decode(model.tokenizer(question).input_ids)
    
    # Find entity position in tokens
    last_name = entity_name.split()[-1]
    entity_pos = None
    for i, token in enumerate(tokenized):
        if last_name.lower() in token.lower():
            entity_pos = i
    
    if entity_pos is None:
        print(f"❌ Could not find entity in tokenized input")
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

# ============================================================================
# Inference Functions
# ============================================================================

def generate_response(prompt, ablated_entities, ablation_factor):
    """Generate response with optional entity ablation"""
    
    if not ablated_entities:
        # Normal generation without ablation
        with model.generate(prompt, remote=False, max_new_tokens=100):
            output = model.generator.output.save()
        response = model.tokenizer.decode(output[0], skip_special_tokens=True)
        return response[len(prompt):].strip()
    
    # Generate with ablation
    tokenized = model.tokenizer.batch_decode(model.tokenizer(prompt).input_ids)
    
    # Find all positions to ablate for each entity
    ablation_positions = []
    for entity in ablated_entities:
        if entity not in NEURON_CACHE:
            continue
            
        last_name = entity.split()[-1]
        # Find ALL occurrences of entity in prompt
        for i, token in enumerate(tokenized):
            if last_name.lower() in token.lower():
                layer, neuron = NEURON_CACHE[entity]
                ablation_positions.append((i, layer, neuron))
    
    with model.generate(prompt, remote=False, max_new_tokens=100) as generator:
        # Apply ablations to all positions
        for pos, layer, neuron in ablation_positions:
            target_layer = model.model.layers[layer].mlp
            target_layer.down_proj.input[0, pos, neuron] *= ablation_factor
        
        output = model.generator.output.save()
    
    response = model.tokenizer.decode(output[0], skip_special_tokens=True)
    return response[len(prompt):].strip()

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
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        
        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            max-width: 1200px;
            width: 100%;
            overflow: hidden;
            display: grid;
            grid-template-columns: 300px 1fr;
            max-height: 90vh;
        }
        
        .sidebar {
            background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
            padding: 20px;
            border-right: 2px solid #dee2e6;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
        }
        
        .sidebar h2 {
            color: #495057;
            margin-bottom: 20px;
            font-size: 18px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1px;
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
            overflow-y: auto;
            min-height: 0;
        }
        
        .entity-list-container::-webkit-scrollbar {
            width: 8px;
        }
        
        .entity-list-container::-webkit-scrollbar-track {
            background: #f1f1f1;
            border-radius: 4px;
        }
        
        .entity-list-container::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 4px;
        }
        
        .entity-list-container::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(135deg, #5568d3 0%, #65408b 100%);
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
            border: 2px solid #e9ecef;
            border-radius: 6px;
            font-size: 14px;
        }
        
        .add-entity-form input:focus {
            outline: none;
            border-color: #667eea;
        }
        
        .btn-primary {
            padding: 10px 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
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
        
        .slider-container {
            margin-top: 10px;
        }
        
        .slider-label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
            font-size: 13px;
            color: #6c757d;
        }
        
        .slider-value {
            font-weight: 600;
            color: #495057;
        }
        
        input[type="range"] {
            width: 100%;
            height: 6px;
            border-radius: 3px;
            background: #e9ecef;
            outline: none;
            -webkit-appearance: none;
        }
        
        input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            cursor: pointer;
        }
        
        input[type="range"]::-moz-range-thumb {
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            cursor: pointer;
            border: none;
        }
        
        .entity-item {
            display: flex;
            align-items: center;
            padding: 12px;
            margin-bottom: 8px;
            background: white;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.2s;
            border: 2px solid transparent;
        }
        
        .entity-item:hover {
            transform: translateX(5px);
            border-color: #667eea;
        }
        
        .entity-item.selected {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-color: #764ba2;
        }
        
        .entity-item input[type="checkbox"] {
            margin-right: 10px;
            width: 18px;
            height: 18px;
            cursor: pointer;
        }
        
        .entity-item label {
            cursor: pointer;
            user-select: none;
            flex: 1;
            font-weight: 500;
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
        }
        
        .user-avatar {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        
        .bot-avatar {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
        }
        
        .message-content {
            flex: 1;
            background: white;
            padding: 15px 20px;
            border-radius: 12px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        }
        
        .message.user .message-content {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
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
            background: white;
            border-top: 2px solid #e9ecef;
            display: flex;
            gap: 15px;
            align-items: center;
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
            transition: all 0.3s;
        }
        
        .btn-reset:hover {
            background: #5a6268;
            transform: translateY(-2px);
        }
        
        #userInput {
            flex: 1;
            padding: 15px 20px;
            border: 2px solid #e9ecef;
            border-radius: 25px;
            font-size: 15px;
            outline: none;
            transition: all 0.3s;
        }
        
        #userInput:focus {
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102,126,234,0.1);
        }
        
        #sendBtn {
            padding: 15px 35px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 25px;
            font-size: 15px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
        }
        
        #sendBtn:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(102,126,234,0.4);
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
            background: white;
            border-radius: 8px;
            margin-top: 20px;
            font-size: 13px;
            color: #6c757d;
        }
        
        .stats-item {
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
        }
        
        .stats-value {
            font-weight: 600;
            color: #495057;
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
            z-index: 1000;
        }
        
        .loading-overlay.active {
            display: flex;
        }
        
        .loading-content {
            background: white;
            padding: 30px 50px;
            border-radius: 15px;
            text-align: center;
        }
        
        .spinner {
            width: 50px;
            height: 50px;
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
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
    <div class="loading-overlay" id="loadingOverlay">
        <div class="loading-content">
            <div class="spinner"></div>
            <h3>Discovering Entity Neuron...</h3>
            <p>This may take 30-60 seconds</p>
        </div>
    </div>
    
    <div class="container">
        <div class="sidebar">
            <h2>🧠 Remove Entity Knowledge</h2>
            
            <div class="control-section">
                <h3>🎚️ Neuron Factor</h3>
                <div class="slider-container">
                    <div class="slider-label">
                        <span>Strength:</span>
                        <span class="slider-value" id="factorValue">-0.35</span>
                    </div>
                    <input type="range" id="ablationFactor" min="-5" max="1" step="0.1" value="-0.35">
                </div>
            </div>
            
            <div class="control-section">
                <h3>➕ Discover New Entity</h3>
                <div class="add-entity-form">
                    <input type="text" id="newEntityName" placeholder="Entity name (e.g., Elon Musk)" />
                    <input type="text" id="newEntityQuestion" placeholder="Test question (optional)" 
                           value="What is {}'s occupation?" />
                    <button class="btn-primary" id="findNeuronBtn">🔍 Find Neuron</button>
                </div>
            </div>
            
            <h2 style="margin: 15px 0 10px 0;">📋 Entities</h2>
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
                <h1>🤖 Entity Knowledge Control</h1>
                <p>Chat with AI while selectively removing entity knowledge</p>
            </div>
            
            <div class="messages" id="messages">
                <div class="message bot">
                    <div class="message-avatar bot-avatar">🤖</div>
                    <div class="message-content">
                        Hello! I'm an AI with controllable entity knowledge. Select entities from the sidebar to remove my knowledge about them, then ask me anything!
                    </div>
                </div>
            </div>
            
            <div class="input-container">
                <button class="btn-reset" id="resetBtn">🔄 Reset</button>
                <input type="text" id="userInput" placeholder="Ask me anything..." />
                <button id="sendBtn">Send</button>
            </div>
        </div>
    </div>
    
    <script>
        const entities = {{ entities|tojson }};
        let selectedEntities = new Set();
        let messageCount = 0;
        let ablationFactor = -0.35;
        
        // Ablation factor slider
        const factorSlider = document.getElementById('ablationFactor');
        const factorValue = document.getElementById('factorValue');
        
        factorSlider.addEventListener('input', (e) => {
            ablationFactor = parseFloat(e.target.value);
            factorValue.textContent = ablationFactor.toFixed(2);
        });
        
        // Find new entity neuron
        const findNeuronBtn = document.getElementById('findNeuronBtn');
        const loadingOverlay = document.getElementById('loadingOverlay');
        
        findNeuronBtn.addEventListener('click', async () => {
            const entityName = document.getElementById('newEntityName').value.trim();
            const question = document.getElementById('newEntityQuestion').value.trim();
            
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
                        entity_name: entityName,
                        question_template: question
                    })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    // Add to entity list
                    entities.push(entityName);
                    addEntityToList(entityName);
                    
                    // Clear form
                    document.getElementById('newEntityName').value = '';
                    
                    alert(`✅ Found neuron for ${entityName}!\nLayer: ${data.layer}, Neuron: ${data.neuron}`);
                } else {
                    alert(`❌ Could not find neuron for ${entityName}\n${data.message}`);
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
            div.innerHTML = `
                <input type="checkbox" id="entity-${entity}" />
                <label for="entity-${entity}">${entity}</label>
            `;
            
            const checkbox = div.querySelector('input');
            checkbox.addEventListener('change', (e) => {
                if (e.target.checked) {
                    selectedEntities.add(entity);
                    div.classList.add('selected');
                } else {
                    selectedEntities.delete(entity);
                    div.classList.remove('selected');
                }
                updateStats();
            });
            
            div.addEventListener('click', (e) => {
                if (e.target !== checkbox) {
                    checkbox.checked = !checkbox.checked;
                    checkbox.dispatchEvent(new Event('change'));
                }
            });
            
            entityList.appendChild(div);
        }
        
        entities.forEach(entity => addEntityToList(entity));
        
        // Message handling
        const messagesDiv = document.getElementById('messages');
        const userInput = document.getElementById('userInput');
        const sendBtn = document.getElementById('sendBtn');
        const resetBtn = document.getElementById('resetBtn');
        
        function addMessage(text, isUser, ablatedEntities = []) {
            const msg = document.createElement('div');
            msg.className = `message ${isUser ? 'user' : 'bot'}`;
            
            let badge = '';
            if (ablatedEntities.length > 0) {
                badge = `<div class="ablation-badge">🧠 ${ablatedEntities.length} entities modified (factor: ${ablationFactor.toFixed(2)})</div>`;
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
            messagesDiv.innerHTML = `
                <div class="message bot">
                    <div class="message-avatar bot-avatar">🤖</div>
                    <div class="message-content">
                        Hello! I'm an AI with controllable entity knowledge. Select entities from the sidebar to remove my knowledge about them, then ask me anything!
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
            sendBtn.innerHTML = '<span class="loading"></span> Thinking...';
            
            messageCount++;
            updateStats();
            
            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: text,
                        ablated_entities: Array.from(selectedEntities),
                        ablation_factor: ablationFactor
                    })
                });
                
                const data = await response.json();
                addMessage(data.response, false, data.ablated_entities);
            } catch (error) {
                addMessage('Sorry, an error occurred. Please try again.', false);
            }
            
            sendBtn.disabled = false;
            sendBtn.innerHTML = 'Send';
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
    return render_template_string(HTML_TEMPLATE, entities=list(ENTITY_NEURONS.keys()))

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = data.get('message', '')
    ablated_entities = data.get('ablated_entities', [])
    ablation_factor = data.get('ablation_factor', DEFAULT_ABLATION_FACTOR)
    
    # Log interaction
    log_interaction({
        "type": "chat",
        "message": user_message,
        "ablated_entities": ablated_entities,
        "ablation_factor": ablation_factor,
        "ip": request.remote_addr
    })
    
    try:
        response = generate_response(user_message, ablated_entities, ablation_factor)
        
        return jsonify({
            "response": response,
            "ablated_entities": ablated_entities
        })
    except Exception as e:
        log_interaction({
            "type": "error",
            "error": str(e),
            "message": user_message
        })
        return jsonify({
            "response": "I encountered an error processing your request.",
            "ablated_entities": []
        }), 500

@app.route('/find_neuron', methods=['POST'])
def find_neuron():
    data = request.json
    entity_name = data.get('entity_name', '')
    question_template = data.get('question_template', "What is {}'s occupation?")
    
    log_interaction({
        "type": "find_neuron",
        "entity_name": entity_name,
        "question_template": question_template,
        "ip": request.remote_addr
    })
    
    try:
        result = find_entity_neuron(entity_name, question_template)
        
        if result:
            layer, neuron = result
            NEURON_CACHE[entity_name] = (layer, neuron)
            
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
    print("🚀 Starting Entity Knowledge Control Demo")
    print("="*60)
    
    # Start Flask in background thread
    thread = threading.Thread(target=run_server)
    thread.daemon = True
    thread.start()
    
    # Setup ngrok tunnel
    print("\n📡 Setting up secure tunnel...")
    public_url = ngrok.connect(5000)
    print(f"\n✅ Demo is live at: {public_url}")
    print(f"\n📊 Logs are being saved to: {LOG_FILE}")
    print("\n" + "="*60)
    print("Press Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    # Keep alive
    try:
        thread.join()
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down...")
        ngrok.disconnect(public_url)
