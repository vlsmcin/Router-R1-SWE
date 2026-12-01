import os
import time
from concurrent.futures import ThreadPoolExecutor

from google import genai
from tqdm import tqdm


# Official Gemini 4 output pricing ($ per 1M output tokens, including thinking tokens)
API_PRICE_1M_TOKENS = {
    "gemini-4-hydrogen": 7.5,
    "gemini-4-neon": 15.0,
    "gemini-4-carbon": 20.0,
}

# Default thinking effort per tier to balance quality, latency, and token cost
DEFAULT_THINKING_LEVEL = {
    "gemini-4-hydrogen": os.environ.get("GEMINI_HYDROGEN_THINKING", "low"),
    "gemini-4-neon": os.environ.get("GEMINI_NEON_THINKING", "medium"),
    "gemini-4-carbon": os.environ.get("GEMINI_CARBON_THINKING", "medium"),
}

VALID_MODELS = {
    "gemini-4-hydrogen": "gemini-4-hydrogen",
    "gemini-4-neon": "gemini-4-neon",
    "gemini-4-carbon": "gemini-4-carbon",
}

AGENT_PROMPT = """\
You are a helpful assistant. \
You are participating in a multi-agent reasoning process, where a router model delegates sub-questions to specialized models like you.

Your task is to do your best to either:
- Answer the question directly, if possible, and provide a brief explanation; or
- Offer helpful and relevant context, background knowledge, or insights related to the question, even if you cannot fully answer it.

If you are completely unable to answer the question or provide any relevant information, clearly state that you cannot assist and instruct the router model to consult another model.

Important constraints:
- Keep your response clear, concise, and informative (preferably under 512 tokens).
- Stay strictly on-topic. Do not include irrelevant or generic content.

Here is the sub-question for you to assist with: {query}
"""

_cached_clients = {}


def get_client(api_key: str = "") -> genai.Client:
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if key not in _cached_clients:
        _cached_clients[key] = genai.Client(api_key=key) if key else genai.Client()
    return _cached_clients[key]


def check_llm_name(target_llm: str):
    """Validate and normalize a target LLM name against the Gemini 4 routing pool."""
    normalized = target_llm.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/"):]
    llm_name = VALID_MODELS.get(normalized, "")
    thinking_level = DEFAULT_THINKING_LEVEL.get(llm_name, "low") if llm_name else ""
    return llm_name, thinking_level


def get_llm_response_via_api(
    prompt: str,
    model: str,
    api_key: str = "",
    thinking_level: str = "",
    max_output_tokens: int = 2048,
    max_retries: int = 5,
    retry_delay: float = 2.0,
):
    """Call a Gemini 4 model via the official google-genai Interactions API."""
    client = get_client(api_key=api_key)
    level = thinking_level or DEFAULT_THINKING_LEVEL.get(model, "low")
    gen_config = {
        "thinking_level": level,
        "max_output_tokens": max_output_tokens,
    }

    last_error = None
    for attempt in range(max_retries):
        try:
            interaction = client.interactions.create(
                model=model,
                input=prompt,
                store=False,
                generation_config=gen_config,
            )
            text = (interaction.output_text or "").strip()
            usage = getattr(interaction, "usage", None)
            out_tokens = (getattr(usage, "total_output_tokens", None) or 0) if usage else 0
            thought_tokens = (getattr(usage, "total_thought_tokens", None) or 0) if usage else 0
            billed_output_tokens = int(out_tokens) + int(thought_tokens)
            return text, billed_output_tokens
        except Exception as e:
            last_error = e
            status_code = getattr(e, "status_code", None) or getattr(e, "code", None)
            err_lower = str(e).lower()
            print(f"[Gemini API error] model={model} attempt={attempt + 1}/{max_retries}: {e}")
            # Fail fast on non-transient client errors (bad request, invalid key, forbidden, not found)
            if status_code in (400, 401, 403, 404) or any(
                tok in err_lower
                for tok in ("invalid_argument", "api_key_invalid", "permission_denied", "not_found", "400", "401", "403", "404")
            ):
                break
            if attempt + 1 < max_retries:
                time.sleep(retry_delay * (2 ** attempt))

    raise RuntimeError(f"Gemini API call failed for {model}: {last_error}")


def _request_task(data):
    q_id, query_text, thinking_level, llm_name, api_key = data
    if not llm_name:
        return q_id, "LLM Name Error", 0.0
    try:
        input_prompt = AGENT_PROMPT.format(query=query_text)
        response_text, billed_tokens = get_llm_response_via_api(
            prompt=input_prompt,
            model=llm_name,
            api_key=api_key,
            thinking_level=thinking_level,
        )
    except Exception as e:
        print(f"[route_service] request failed for {llm_name}: {e}")
        return q_id, "API Request Error", 0.0

    cost = billed_tokens * API_PRICE_1M_TOKENS[llm_name]
    return q_id, response_text, cost


def access_routing_pool(queries, api_key: str = "", api_base: str = "", max_workers: int = 8):
    """Route a batch of `<LLM-Name>:<Query>` requests to the Gemini 4 pool in parallel."""
    del api_base  # Kept optional for backwards call-site compatibility; google-genai uses official v1 endpoint
    task_args = []
    for q_id, single_query in enumerate(queries):
        if ":" not in single_query:
            llm_name, thinking_level, query_text = "", "", single_query.strip()
        else:
            target_llm, query_text = single_query.split(":", 1)
            llm_name, thinking_level = check_llm_name(target_llm)
            query_text = query_text.strip()
        task_args.append((q_id, query_text, thinking_level, llm_name, api_key))

    results = []
    workers = max(1, min(max_workers, len(task_args))) if task_args else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for r in tqdm(pool.map(_request_task, task_args), total=len(task_args), desc="Routing", ncols=90, disable=len(task_args) <= 1):
            results.append(r)

    results.sort(key=lambda x: x[0])
    return {
        "result": [r[1] for r in results],
        "completion_tokens_list": [r[2] for r in results],
    }
