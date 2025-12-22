// Global state
const entities = ENTITIES;  // Passed from Flask template
const entityFactors = {};
let selectedEntities = new Set();
let messageCount = 0;
let initialDemoLoaded = false;


// ============================================================================
// Mobile Menu Handling
// ============================================================================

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

// ============================================================================
// Export Modal Handling
// ============================================================================

const exportModal = document.getElementById('exportModal');
const openExportBtn = document.getElementById('openExportBtn');
const closeExportModal = document.getElementById('closeExportModal');
const generateCodeBtn = document.getElementById('generateCodeBtn');
const copyCodeBtn = document.getElementById('copyCodeBtn');

openExportBtn.addEventListener('click', () => {
    // Show selected ablations
    const ablationsList = document.getElementById('exportAblationsList');
    
    if (selectedEntities.size === 0) {
        ablationsList.innerHTML = '<p style="color: #dc3545;">No entities selected. Please select at least one entity to ablate.</p>';
        generateCodeBtn.disabled = true;
    } else {
        let html = '<ul style="list-style: none; padding: 0;">';
        selectedEntities.forEach(entity => {
            const factor = entityFactors[entity];
            html += `<li style="padding: 5px 0;">• ${entity}: ${factor.toFixed(2)}</li>`;
        });
        html += '</ul>';
        ablationsList.innerHTML = html;
        generateCodeBtn.disabled = false;
    }
    
    exportModal.classList.add('active');
    document.getElementById('codeOutput').style.display = 'none';
});

closeExportModal.addEventListener('click', () => {
    exportModal.classList.remove('active');
});

exportModal.addEventListener('click', (e) => {
    if (e.target === exportModal) {
        exportModal.classList.remove('active');
    }
});

generateCodeBtn.addEventListener('click', async () => {
    generateCodeBtn.disabled = true;
    generateCodeBtn.textContent = 'Generating...';
    
    const modelName = document.getElementById('modelName').value.trim() || 'ablated-qwen-2.5-7b';
    
    const ablations = {};
    selectedEntities.forEach(entity => {
        ablations[entity] = entityFactors[entity];
    });
    
    try {
        const response = await fetch('/generate_export_code', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                entity_ablations: ablations,
                model_name: modelName
            })
        });
        
        const data = await response.json();
        
        document.getElementById('exportCode').textContent = data.code;
        document.getElementById('codeOutput').style.display = 'block';
        
        // Scroll to code
        document.getElementById('codeOutput').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    } catch (error) {
        alert('Error generating export code. Please try again.');
    }
    
    generateCodeBtn.disabled = false;
    generateCodeBtn.textContent = 'Generate Export Code';
});

copyCodeBtn.addEventListener('click', () => {
    const code = document.getElementById('exportCode').textContent;
    navigator.clipboard.writeText(code).then(() => {
        const originalText = copyCodeBtn.textContent;
        copyCodeBtn.textContent = '✓ Copied!';
        setTimeout(() => {
            copyCodeBtn.textContent = originalText;
        }, 2000);
    });
});

// ============================================================================
// Entity Management
// ============================================================================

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

// ============================================================================
// Chat Message Handling
// ============================================================================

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

// ============================================================================
// Initial Demo
// ============================================================================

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
