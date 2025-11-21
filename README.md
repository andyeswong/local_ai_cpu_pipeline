# 🧠 SmolLM Node Workflow

A no-code Flask application demonstrating multi-LLM workflows using SmolLM models. Create multiple LLM nodes with custom system prompts and chain them together to build complex AI pipelines. Choose between SmolLM v1 and SmolLM2, switch between CPU and GPU, and watch your workflow execute in real-time!

## ✨ Features

- **Visual Node Builder**: Create and manage multiple LLM nodes with a clean UI
- **Custom System Prompts**: Define unique behaviors for each node
- **Sequential Workflows**: Chain nodes together - output from one becomes input to the next
- **Context Preservation**: Each node receives both the original user prompt AND previous context via JSON
- **Real-time Streaming**: Watch each node process in real-time with live updates via Server-Sent Events
- **Visual Feedback**: Animated spinners show which node is processing, checkmarks show completion
- **Model Selection**: Choose between SmolLM v1 and SmolLM2 (135M, 360M, 1.7B variants)
- **GPU/CPU Toggle**: Switch between CPU and GPU inference with one click
- **Resource Monitoring**: Real-time CPU, Memory, and GPU usage display with live progress bars
- **Flexible Deployment**: Runs on CPU or GPU with models ranging from 135M to 1.7B parameters
- **Tailwind CSS**: Beautiful, responsive interface

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: First run will download the default SmolLM2-360M model (~720MB). You can switch to other models through the UI.

### 2. Run the Application

```bash
python app.py
```

The server will start on `http://localhost:5000`

### 3. Open in Browser

Navigate to `http://localhost:5000` and you'll see the node interface with 3 pre-configured example nodes!

## 🎯 How to Use

### Model Selection

Choose your preferred model from the dropdown:

**SmolLM2 (Recommended - Newer)**:
- **SmolLM2-135M**: Ultra-fast, minimal memory (~270MB)
- **SmolLM2-360M**: Balanced performance (default, ~720MB)
- **SmolLM2-1.7B**: Best quality (~3.4GB)

**SmolLM v1**:
- **SmolLM-135M**: Original fast model
- **SmolLM-360M**: Original balanced model
- **SmolLM-1.7B**: Original quality model

The model will reload automatically when you select a different one (~10-30 seconds depending on size).

### Creating Nodes

1. Click **"+ Add Node"** to create a new LLM node
2. Give it a descriptive name (e.g., "Storyteller", "Critic", "Editor")
3. Write a **system prompt** that defines the node's behavior
4. Set **max tokens** for the response length (10-500)

### Running Workflows

1. Enter your **initial input** in the text area
2. Click **"▶ Execute Workflow"**
3. Watch as each node processes the input sequentially
4. See the final output in the results panel

### Device Selection (CPU/GPU)

The application supports both CPU and GPU inference:

1. **CPU Mode** (Default):
   - Works on any machine
   - Slower inference (~10-30 seconds per node)
   - Lower memory usage

2. **GPU Mode** (If available):
   - Click the **"🎮 GPU"** button to switch
   - Much faster inference (~1-5 seconds per node)
   - Requires CUDA-compatible GPU
   - Model will be reloaded on the GPU (takes ~10 seconds)

The status badge will show "✓ Model Loaded on CPU" or "✓ Model Loaded on GPU"

### Resource Monitoring

Real-time monitoring shows:
- **CPU Usage**: Percentage and progress bar
- **Memory Usage**: Used/Total GB with percentage
- **GPU Usage**: Memory usage when running on GPU (shown when GPU is active)

Updates every 2 seconds to show current resource consumption.

### Example Workflow

**Node 1 - Storyteller**
- System Prompt: "You are a creative storyteller. Take any input and create an imaginative short story."

**Node 2 - Critic**
- System Prompt: "You are a critic. Analyze the story and provide constructive feedback."

**Node 3 - Editor**
- System Prompt: "You are an editor. Improve the story based on the feedback received."

**Initial Input**: "Tell me a short story about a robot."

The workflow will:
1. Generate a story (Node 1)
2. Critique the story (Node 2)
3. Create an improved version (Node 3)

### Context Preservation

To maintain consistency across the workflow, each node (after the first) receives input in this JSON format:

```json
{
  "user_original_prompt": "Tell me a short story about a robot.",
  "prev_model_context": "<output from previous node>"
}
```

This ensures:
- **Original intent is never lost** - All nodes can reference the user's original request
- **Context flows forward** - Each node sees what the previous node produced
- **Better consistency** - Models can align their output with both the original goal and previous work

The UI displays this clearly, showing both the original prompt and the previous output for each node

### Real-time Streaming

The application uses **Server-Sent Events (SSE)** to stream results as each node completes:

1. **Initialization** - All nodes appear as gray placeholders in "Waiting..." state
2. **Processing** - Active node turns yellow with an animated spinner
3. **Complete** - Node turns green with a ✓ checkmark and displays the output
4. **Communication** - Watch the data flow from node to node in real-time

This provides immediate feedback and shows the "thinking process" of each LLM, making the workflow transparent and engaging. No more waiting for the entire pipeline to finish!

## 🏗️ Architecture

- **Backend**: Flask (Python)
- **Frontend**: HTML + Tailwind CSS + Vanilla JavaScript
- **Model**: SmolLM3-3B from HuggingFace Transformers
- **API Endpoints**:
  - `GET /`: Main application page
  - `POST /api/execute_node`: Execute a single node
  - `POST /api/execute_workflow`: Execute multiple nodes in sequence (legacy)
  - `POST /api/execute_workflow_stream`: Execute workflow with real-time SSE streaming
  - `GET /api/model_status`: Check if model is loaded, current device, and available models
  - `POST /api/change_device`: Switch between CPU and GPU
  - `POST /api/change_model`: Switch between different SmolLM models
  - `GET /api/resources`: Get real-time resource usage (CPU, Memory, GPU)
- **Monitoring**: Uses `psutil` for CPU/Memory and `GPUtil` for GPU metrics

## 📊 Performance Notes

### Model Sizes & Memory
- **SmolLM2-135M**: ~270MB disk, ~500MB RAM/VRAM
- **SmolLM2-360M**: ~720MB disk, ~1.5GB RAM/VRAM (default)
- **SmolLM2-1.7B**: ~3.4GB disk, ~5GB RAM/VRAM
- **SmolLM v1 models**: Similar sizes to SmolLM2 equivalents

### Speed (approximate)
**CPU Mode**:
- 135M models: 2-10 seconds per node
- 360M models: 5-20 seconds per node
- 1.7B models: 15-60 seconds per node

**GPU Mode** (with CUDA):
- 135M models: <1 second per node
- 360M models: 1-3 seconds per node
- 1.7B models: 3-8 seconds per node

### Other
- **Threading**: Model uses thread lock to prevent concurrent access issues
- **Device Switching**: Model reload takes ~10 seconds when switching devices
- **Model Switching**: Model reload takes 10-30 seconds depending on model size

## 🛠️ Customization Ideas

- Add parallel node execution (instead of sequential)
- Implement node connections/branching logic
- Save and load workflow templates
- Add different model options (SmolLM3-1B for faster inference)
- Export workflow results to file
- Add temperature and other generation parameters

## 📝 Requirements

- Python 3.8+
- **RAM/VRAM**:
  - Minimum: 1GB (for 135M models)
  - Recommended: 2-3GB (for 360M models)
  - For 1.7B models: 6-8GB
- **Disk Space**: 0.5GB - 4GB depending on model size
- Modern web browser
- **Optional**: CUDA-compatible GPU for faster inference

## 🤝 Contributing

Feel free to fork and modify! Some ideas:
- Add drag-and-drop node positioning
- Implement visual node connections
- Add more generation parameters
- Support for other small models

## 📄 License

This is a demo project for educational purposes.

---

**Built with SmolLM3 - Small models, big possibilities! 🚀**
