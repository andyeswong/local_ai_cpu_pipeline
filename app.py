from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import threading
import json
import time
import psutil
try:
    import GPUtil
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

app = Flask(__name__)

# Available models (using Instruct versions for better instruction following)
AVAILABLE_MODELS = {
    "smollm-135m": "HuggingFaceTB/SmolLM-135M-Instruct",
    "smollm-360m": "HuggingFaceTB/SmolLM-360M-Instruct",
    "smollm-1.7b": "HuggingFaceTB/SmolLM-1.7B-Instruct",
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "smollm3-3b": "HuggingFaceTB/SmolLM3-3B"
}

# Global variables for model and tokenizer
model = None
tokenizer = None
model_lock = threading.Lock()
current_device = "cuda"  # Default to GPU
current_model_name = "smollm2-360m"  # Default model

def load_model(device="cuda", model_name="smollm2-360m"):
    """Load the specified SmolLM model and tokenizer on specified device"""
    global model, tokenizer, current_device, current_model_name

    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Model {model_name} not available. Choose from: {list(AVAILABLE_MODELS.keys())}")

    model_path = AVAILABLE_MODELS[model_name]
    print(f"Loading {model_name} ({model_path}) on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    current_model_name = model_name

    # Move model to specified device
    if device == "cuda" and torch.cuda.is_available():
        model = model.to("cuda")
        current_device = "cuda"
        print(f"Model loaded on GPU: {torch.cuda.get_device_name(0)}")
    else:
        model = model.to("cpu")
        current_device = "cpu"
        print("Model loaded on CPU")

    print(f"Model {model_name} loaded successfully!")

def generate_response(system_prompt, user_message, max_tokens=100):
    """Generate a response using the SmolLM model"""
    with model_lock:
        # Check if tokenizer has chat template
        if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None:
            # Use chat template if available
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ]
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False
            ).to(model.device)
        else:
            # Fallback: Simple text formatting for models without chat template
            prompt = f"{system_prompt}\n\n {user_message}\n "
            inputs = tokenizer(prompt, return_tensors="pt", return_attention_mask=True).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2
        )
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

        return response

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/execute_node', methods=['POST'])
def execute_node():
    """Execute a single node with system prompt and user message"""
    try:
        data = request.json
        system_prompt = data.get('system_prompt', '')
        user_message = data.get('user_message', '')
        max_tokens = data.get('max_tokens', 100)

        if not user_message:
            return jsonify({'error': 'User message is required'}), 400

        response = generate_response(system_prompt, user_message, max_tokens)

        return jsonify({
            'success': True,
            'response': response
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/execute_workflow', methods=['POST'])
def execute_workflow():
    """Execute multiple nodes in sequence with context preservation"""
    try:
        import json

        data = request.json
        nodes = data.get('nodes', [])
        initial_input = data.get('initial_input', '')

        if not nodes:
            return jsonify({'error': 'No nodes provided'}), 400

        results = []
        previous_context = ""
        original_prompt = initial_input

        for i, node in enumerate(nodes):
            system_prompt = node.get('system_prompt', '')
            max_tokens = node.get('max_tokens', 100)

            # For first node, use original input directly
            if i == 0:
                current_input = initial_input
            else:
                # For subsequent nodes, pass JSON with original prompt and previous context
                context_data = {
                    "user_original_prompt": original_prompt,
                    "prev_model_context": previous_context
                }
                current_input = json.dumps(context_data)

            response = generate_response(system_prompt, current_input, max_tokens)

            results.append({
                'node_id': node.get('id', i),
                'node_name': node.get('name', f'Node {i+1}'),
                'input': current_input,
                'output': response,
                'is_first_node': i == 0
            })

            # Update previous context for next node
            previous_context = response

        return jsonify({
            'success': True,
            'results': results,
            'final_output': previous_context,
            'original_prompt': original_prompt
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/execute_workflow_stream', methods=['POST'])
def execute_workflow_stream():
    """Execute multiple nodes in sequence with real-time streaming"""
    def generate():
        try:
            data = request.json
            nodes = data.get('nodes', [])
            initial_input = data.get('initial_input', '')

            if not nodes:
                yield f"data: {json.dumps({'error': 'No nodes provided'})}\n\n"
                return

            previous_context = ""
            original_prompt = initial_input

            # Send initial status
            yield f"data: {json.dumps({'type': 'start', 'total_nodes': len(nodes), 'original_prompt': original_prompt})}\n\n"

            for i, node in enumerate(nodes):
                node_id = node.get('id', i)
                node_name = node.get('name', f'Node {i+1}')
                system_prompt = node.get('system_prompt', '')
                max_tokens = node.get('max_tokens', 100)

                # Send node start event
                yield f"data: {json.dumps({'type': 'node_start', 'node_id': node_id, 'node_name': node_name, 'index': i})}\n\n"

                # Prepare input
                if i == 0:
                    current_input = initial_input
                else:
                    # Use a clearer format that smaller models can understand better
                    current_input = f"""ORIGINAL REQUEST: {original_prompt}

PREVIOUS OUTPUT: {previous_context}

Based on the above, please complete your task."""

                # Generate response with timing
                start_time = time.time()
                response = generate_response(system_prompt, current_input, max_tokens)
                end_time = time.time()
                response_time = round(end_time - start_time, 2)

                # Send node complete event with result
                result_data = {
                    'type': 'node_complete',
                    'node_id': node_id,
                    'node_name': node_name,
                    'index': i,
                    'input': current_input,
                    'output': response,
                    'is_first_node': i == 0,
                    'response_time': response_time
                }
                yield f"data: {json.dumps(result_data)}\n\n"

                # Update previous context for next node
                previous_context = response

            # Send final completion event
            yield f"data: {json.dumps({'type': 'complete', 'final_output': previous_context})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

    return Response(stream_with_context(generate()), mimetype='text/event-stream')

@app.route('/api/model_status', methods=['GET'])
def model_status():
    """Check if model is loaded"""
    gpu_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else None

    return jsonify({
        'loaded': model is not None,
        'device': current_device,
        'model_name': current_model_name,
        'available_models': AVAILABLE_MODELS,
        'gpu_available': gpu_available,
        'gpu_name': gpu_name
    })

@app.route('/api/change_device', methods=['POST'])
def change_device():
    """Change device (CPU/GPU) and reload model"""
    global model, tokenizer
    try:
        data = request.json
        device = data.get('device', 'cpu')

        if device == 'cuda' and not torch.cuda.is_available():
            return jsonify({'success': False, 'error': 'GPU not available'}), 400

        # Reload model on new device (keep current model)
        with model_lock:
            load_model(device, current_model_name)

        return jsonify({
            'success': True,
            'device': current_device,
            'model_name': current_model_name,
            'message': f'Model moved to {current_device}'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/change_model', methods=['POST'])
def change_model():
    """Change the model and reload"""
    global model, tokenizer
    try:
        data = request.json
        model_name = data.get('model_name', 'smollm3-360m')

        if model_name not in AVAILABLE_MODELS:
            return jsonify({'success': False, 'error': f'Model {model_name} not available'}), 400

        # Reload with new model (keep current device)
        with model_lock:
            load_model(current_device, model_name)

        return jsonify({
            'success': True,
            'model_name': current_model_name,
            'device': current_device,
            'message': f'Loaded {model_name} on {current_device}'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/resources', methods=['GET'])
def get_resources():
    """Get current resource usage"""
    try:
        # CPU usage
        cpu_percent = psutil.cpu_percent(interval=0.1)
        cpu_count = psutil.cpu_count()

        # Memory usage
        memory = psutil.virtual_memory()
        memory_used_gb = memory.used / (1024 ** 3)
        memory_total_gb = memory.total / (1024 ** 3)
        memory_percent = memory.percent

        # GPU usage
        gpu_data = []
        if torch.cuda.is_available() and GPU_AVAILABLE:
            try:
                gpus = GPUtil.getGPUs()
                for gpu in gpus:
                    gpu_data.append({
                        'id': gpu.id,
                        'name': gpu.name,
                        'load': gpu.load * 100,
                        'memory_used': gpu.memoryUsed,
                        'memory_total': gpu.memoryTotal,
                        'memory_percent': (gpu.memoryUsed / gpu.memoryTotal * 100) if gpu.memoryTotal > 0 else 0,
                        'temperature': gpu.temperature
                    })
            except:
                pass

        # Process specific memory (model memory)
        process = psutil.Process()
        process_memory_gb = process.memory_info().rss / (1024 ** 3)

        return jsonify({
            'cpu': {
                'percent': cpu_percent,
                'count': cpu_count
            },
            'memory': {
                'used_gb': round(memory_used_gb, 2),
                'total_gb': round(memory_total_gb, 2),
                'percent': memory_percent,
                'process_gb': round(process_memory_gb, 2)
            },
            'gpu': gpu_data,
            'current_device': current_device
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Load model before starting the server
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
