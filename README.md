rol
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
python main.py
```

## 🚀 Usage

### Running Locally
```bash
python main.py
```

The application will:
1. Load the Qwen2.5-7B model
2. Start a Flask server on port 5000
3. Create an ngrok tunnel for public access
4. Display the public URL

### Running on Google Colab

1. Upload `main.py` to Colab
2. Enable GPU runtime (Runtime > Change runtime type > GPU)
3. Run all cells
4. Access via the ngrok URL

### Example Queries

Try these prompts to see neuron ablation in action:

- **With Donald Trump ablated**: "Fact: the wife of Trump is"
- **With Paris ablated**: "What is the capital of France?"
- **With FBI ablated**: "What does FBI stand for?"

## 🧠 # Neural Entity Control System

A web-based interface for controlling AI entity knowledge through targeted neuron ablation.

## 🎯 Features

- **Selective Knowledge Suppression**: Remove specific entity knowledge from AI responses
- **Real-time Neuron Discovery**: Find and save neurons for new entities
- **Individual Ablation Control**: Adjust ablation strength per entity
- **Professional Matrix UI**: Cyberpunk-inspired dark theme
- **Mobile Friendly**: Responsive design for all devices

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- Google Colab account (for easy GPU access)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/neural-entity-control.git
cd neural-entity-contHow It Works

1. **Neuron Discovery**: Uses ablation testing across layers 1-4 to find critical neurons
2. **Entity Detection**: Matches entity names in tokenized input
3. **Targeted Ablation**: Multiplies neuron activations by ablation factor
4. **Response Generation**: Model generates output with suppressed entity knowledge

## 📊 Pre-configured Entities

- Donald Trump (Layer 1, Neuron 11948)
- Barack Obama (Layer 2, Neuron 10941)
- Billy Joel (Layer 2, Neuron 8277)
- Jennifer Aniston (Layer 3, Neuron 1794)
- Paris (Layer 1, Neuron 231)
- FBI (Layer 2, Neuron 11955)
- And more...

## 🔧 Configuration

Edit `config.py` to customize:
- Default ablation factor
- Model selection
- Entity neurons
- Logging settings

## 📝 License

MIT License - See LICENSE file for details

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## ⚠️ Disclaimer

This is a research tool for understanding neural network behavior. Use responsibly and ethically.
