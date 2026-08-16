# Deployment

After `secforge merge`, you have a standalone transformers model in
`models/secforge-merged/`. Three ways to put it to work.

## 1. OpenAI-compatible HTTP server (built-in)

```bash
secforge serve --model models/secforge-merged --host 127.0.0.1 --port 8000
```

- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE and non-streaming)
- `GET /health`

Any OpenAI-compatible client works — including the ai-toolkit CLIs:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=sk-local            # server ignores the key
export AI_MODEL=models/secforge-merged
ai-chat
```

## 2. GGUF + Ollama (fast, tiny footprint)

Convert the merged model to GGUF and run it with [Ollama](https://ollama.com)
or [llama.cpp](https://github.com/ggml-org/llama.cpp).

```bash
# 1. Clone llama.cpp and convert (safetensors -> GGUF, Q4_K_M)
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
python convert_hf_to_gguf.py ../models/secforge-merged --outfile secforge-q4.gguf --outtype q4_0

# 2. Create an Ollama model from it
#    Modelfile:
#      FROM ./secforge-q4.gguf
#      TEMPLATE "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n<|im_start|>assistant\n"
#      PARAMETER temperature 0.2
ollama create secforge -f Modelfile
ollama run secforge
```

You can then point an OpenAI-compatible client at Ollama:
`OPENAI_BASE_URL=http://127.0.0.1:11434/v1`.

## 3. Docker (quick API container)

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -e ".[train]"
COPY . .
EXPOSE 8000
CMD ["secforge", "serve", "--model", "models/secforge-merged", "--host", "0.0.0.0"]
```

Build with the merged model baked in (or mount it as a volume).

## Production notes

- **Resource use**: the 4-bit server path keeps memory low; for higher
  throughput consider vLLM with the merged FP16 model on a bigger GPU.
- **Concurrency**: the built-in server is single-model and best for local/CI
  use. For many concurrent users, front it with a queue or use vLLM.
- **Secrets**: the server does not need an API key; if you protect it, put it
  behind a reverse proxy with TLS.
- **The model decides scope**: the system prompt asks the model to decline
  out-of-scope requests; keep it enabled in production.

## Where to go from here

- Push the merged model (or just the adapter) to the Hugging Face Hub and
  share it: `huggingface-cli upload models/secforge-merged`.
- Add a dedicated `Modelfile` and Dockerfile to this repo when the model is
  stable (planned — see [roadmap.md](roadmap.md)).
