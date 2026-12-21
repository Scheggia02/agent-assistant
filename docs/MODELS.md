# Choosing a local model

Use any compatible local Ollama chat model. Only models that support reasoning
can use `/think on`. Tags without a custom sampling preset use the shared
options in [config.py](../src/agent_assistant/config.py).

## Startup order

1. `OLLAMA_MODEL` explicitly selects a model for this launch. The app checks
   it even if listing installed models fails. If validation fails, choose a
   model manually. The app leaves your saved choice intact.
2. An installed model saved with `/model <name>` takes priority over project defaults.
3. The app uses `DEFAULT_MODEL` (currently `qwen3.5:9b`) if installed.
4. With only one other model, the app checks for local model metadata and
   text generation support. Otherwise, select one with `/model <name>`.

[Application._model_candidates](../src/agent_assistant/application.py) owns this
order. A bare name and its `:latest` tag share one menu entry. The CLI and
desktop save the installed spelling after a successful manual selection.
Automatic choices leave your saved preference unchanged. If you have no
chat models, run `ollama pull <name>` in a shell and select it in the app.

## Capabilities

[OllamaClient.set_model](../src/agent_assistant/llm/ollama_client.py) checks
local metadata and completion support before replacing the
active model. An invalid manual choice leaves the old model and settings intact.
The saved thinking preference takes effect whenever the active model supports
it. The first call to `chat` triggers generation. Switching or quitting asks
Ollama to unload a model only if this session used it.

## Example results

These are observations from one laptop. [Benchmark instructions](BENCHMARKS.md)
explain how to compare models on your hardware.

| Model | Use for | Skip when | Study¹ | Tokens/s |
|---|---|---|---:|---:|
| Gemma 4 E4B | Everyday chat and precise instructions | You need instant answers | 29/35 | 24.2 |
| Bonsai 2 | Math and worked examples | You want short voice replies | 30/35 | 28.0 |
| Qwen 3.5 4B | Quick voice commands | You need reliable calculus | 19/35 | 23.2 |

¹ One uncapped light run on a Radeon 880M, thinking off. Scores include manually reviewed answers. All three scored 5/5 on tools.

Median time to generate a numerical reply was 0.11s for Qwen, 4.22s for Gemma and 9.80s for Bonsai.

On this 16 GB laptop, skip Qwen 9B Q6 for speed, Q8 for memory pressure and Gemma 12B with thinking for heat and latency.
