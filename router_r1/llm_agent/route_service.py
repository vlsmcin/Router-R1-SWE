import json
import os
import time
import urllib.error
import urllib.request

import openai
from tqdm import tqdm
from multiprocessing.dummy import Pool as ThreadPool


GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

# Default Gemini models by capability/cost tier (override via env vars if needed)
GEMINI_TIER_MODELS = {
    "lite": os.environ.get("GEMINI_LITE_MODEL", "gemini-flash-lite-latest"),
    "flash": os.environ.get("GEMINI_FLASH_MODEL", "gemini-flash-latest"),
    "pro": os.environ.get("GEMINI_PRO_MODEL", "gemini-pro-latest"),
}

_cached_clients = {}


def is_gemini_api(base_url: str) -> bool:
    return "generativelanguage.googleapis.com" in (base_url or "").lower()


def _call_gemini_native(prompt: str,
                        model: str,
                        api_key: str,
                        temperature: float = 1.0,
                        top_p: float = 1.0,
                        max_tokens: int = 1024,
                        timeout: int = 60):
    """Call Google's native Gemini generateContent REST API directly (avoids OpenAI-compat 404 quirks)."""
    model_id = model.strip()
    if model_id.startswith("models/"):
        model_id = model_id[len("models/"):]

    url = f"{GEMINI_NATIVE_BASE_URL}/models/{model_id}:generateContent"
    payload = {
        "contents": [
            {"role": "user", "parts": [{"text": prompt}]}
        ],
        "generationConfig": {
            "temperature": temperature,
            "topP": top_p,
            "maxOutputTokens": max_tokens,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError(f"Gemini returned no candidates: {data}")

    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text:
        text = "".join(p.get("text", "") for p in parts)

    usage = data.get("usageMetadata") or {}
    completion_tokens = usage.get("candidatesTokenCount", 0) or 0
    return text, completion_tokens


def get_client(
    base_url="",
    api_key="",
    max_retries=2,
    timeout=60
):
    cache_key = (base_url, api_key)
    if cache_key not in _cached_clients:
        _cached_clients[cache_key] = openai.OpenAI(
            base_url=base_url,
            api_key=api_key,
            max_retries=max_retries,
            timeout=timeout
        )
    return _cached_clients[cache_key]


def get_llm_response_via_api(prompt,
                             LLM_MODEL="",
                             base_url="",
                             api_key="",
                             TAU=1.0,
                             TOP_P=1.0,
                             SEED=42,
                             MAX_TRIALS=10,
                             TIME_GAP=5):
    '''
    res = get_llm_response_via_api(prompt='hello')  # Default: TAU Sampling (TAU=1.0)
    res = get_llm_response_via_api(prompt='hello', TAU=0)  # Greedy Decoding
    res = get_llm_response_via_api(prompt='hello', TAU=0.5, N=2, SEED=None)  # Return Multiple Responses w/ TAU Sampling
    '''
    use_gemini_native = is_gemini_api(base_url)

    if not use_gemini_native:
        client = get_client(base_url=base_url, api_key=api_key)
        request_kwargs = {
            "model": LLM_MODEL,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": TAU,
            "top_p": TOP_P,
            "max_tokens": 512,
        }
        if SEED is not None:
            request_kwargs["seed"] = SEED

    completion = None
    last_error = None

    while MAX_TRIALS:
        MAX_TRIALS -= 1
        try:
            if use_gemini_native:
                return _call_gemini_native(
                    prompt=prompt,
                    model=LLM_MODEL,
                    api_key=api_key,
                    temperature=TAU,
                    top_p=TOP_P,
                    max_tokens=1024,
                )
            completion = client.chat.completions.create(**request_kwargs)
            break
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            last_error = f"HTTP {e.code} for {LLM_MODEL}: {body}"
            print(last_error)
            if e.code in (400, 401, 403, 404):
                break
            print("Retrying...")
            time.sleep(TIME_GAP)
        except Exception as e:
            status_code = getattr(e, "status_code", None)
            resp_text = ""
            resp = getattr(e, "response", None)
            if resp is not None:
                try:
                    resp_text = f" | body={resp.text}"
                except Exception:
                    pass
            last_error = f"{e}{resp_text}"
            print(last_error)
            err_msg = last_error.strip().lower()
            if status_code in (400, 401, 403, 404) or any(k in err_msg for k in (
                "request timed out",
                "invalid_argument",
                "api_key_invalid",
                "api key not valid",
                "not found",
                "permission denied",
                "error code: 400",
                "error code: 401",
                "error code: 403",
                "error code: 404",
            )):
                break
            print("Retrying...")
            time.sleep(TIME_GAP)

    if completion is None:
        raise Exception("API call failed (remaining trials={}): {}".format(MAX_TRIALS, last_error))
    contents = completion.choices
    meta_info = completion.usage
    completion_tokens = meta_info.completion_tokens if meta_info and meta_info.completion_tokens is not None else 0
    # prompt_tokens = meta_info.prompt_tokens
    # total_tokens = meta_info.total_tokens
    # print(completion_tokens, prompt_tokens, total_tokens)
    if len(contents) == 1:
        return contents[0].message.content, completion_tokens
    else:
        return [c.message.content for c in contents], completion_tokens


API_PRICE_1M_TOKENS = {
    "qwen/qwen2.5-7b-instruct": 0.3,
    "meta/llama-3.1-70b-instruct": 0.88,
    "meta/llama-3.1-8b-instruct": 0.18,
    "mistralai/mistral-7b-instruct-v0.3": 0.2,
    "mistralai/mixtral-8x22b-instruct-v0.1": 1.2,
    "google/gemma-2-27b-it": 0.8,
    "writer/palmyra-creative-122b": 1.8,
    "nvidia/llama3-chatqa-1.5-8b": 0.18,
    "nvidia/llama-3.1-nemotron-51b-instruct": 0.6,
    "nvidia/llama-3.3-nemotron-super-49b-v1": 0.6,
    "ibm/granite-3.0-8b-instruct": 0.18,
    # Google Gemini API output pricing ($ per 1M output tokens)
    "gemini-flash-lite-latest": 0.4,
    "gemini-flash-latest": 2.5,
    "gemini-pro-latest": 10.0,
    "gemini-2.5-flash-lite": 0.4,
    "gemini-2.5-flash": 2.5,
    "gemini-2.5-pro": 10.0,
    "gemini-3-flash-preview": 2.5,
    "gemini-3.1-flash-lite": 0.4,
    "gemini-3.1-pro-preview": 10.0,
    "gemini-3.5-flash-lite": 0.4,
    "gemini-3.5-flash": 2.5,
    "gemini-3.6-flash": 2.5,
    "gemini-3.8-flash": 2.5,
    "gemma-3-27b-it": 0.2,
    "gemma-3-12b-it": 0.1,
}

# Maps legacy NVIDIA NIM model IDs to Gemini tiers when using Gemini's API endpoint
LEGACY_TO_GEMINI_TIER = {
    "meta/llama-3.1-8b-instruct": "lite",
    "mistralai/mistral-7b-instruct-v0.3": "lite",
    "nvidia/llama3-chatqa-1.5-8b": "lite",
    "ibm/granite-3.0-8b-instruct": "lite",
    "qwen/qwen2.5-7b-instruct": "flash",
    "google/gemma-2-27b-it": "flash",
    "nvidia/llama-3.1-nemotron-51b-instruct": "flash",
    "nvidia/llama-3.3-nemotron-super-49b-v1": "flash",
    "meta/llama-3.1-70b-instruct": "pro",
    "mistralai/mixtral-8x22b-instruct-v0.1": "pro",
    "writer/palmyra-creative-122b": "pro",
}


AGENT_PROMPT = """
You are a helpful assistant. \
You are participating in a multi-agent reasoning process, where a base model delegates sub-questions to specialized models like you. \
\nYour task is to do your **absolute best** to either: \n
    + Answer the question directly, if possible, and provide a brief explanation; or \n
    + Offer helpful and relevant context, background knowledge, or insights related to the question, even if you cannot fully answer it. \

If you are completely unable to answer the question or provide any relevant or helpful information, you must: \n
    + Clearly state that you are unable to assist with this question, and \n
    + Explicitly instruct the base model to consult other LLMs for further assistance. \

**Important Constraints**: \n
    + Keep your response clear, concise, and informative (preferably under 512 tokens). Your response will help guide the base model’s reasoning and next steps. \n
    + Stay strictly on-topic. Do not include irrelevant or generic content. \

\n\nHere is the sub-question for you to assist with: {query}\n
"""


def _get_price_per_1m_tokens(llm_name: str) -> float:
    if llm_name in API_PRICE_1M_TOKENS:
        return API_PRICE_1M_TOKENS[llm_name]
    lower = llm_name.lower()
    if "gemini" in lower:
        if "lite" in lower:
            return 0.4
        if "pro" in lower:
            return 10.0
        return 2.5
    return 0.0


def request_task(data):
    q_id, query_text, TAU, LLM_NAME, api_base, api_key = data
    if LLM_NAME == "":
        print("LLM Name Error")
        return q_id, "LLM Name Error", 0.0
    print(LLM_NAME)
    try:
        input_prompt = AGENT_PROMPT.format_map({"query": query_text})
        single_response, completion_tokens = get_llm_response_via_api(prompt=input_prompt,
                                                                      base_url=api_base,
                                                                      api_key=api_key,
                                                                      TAU=TAU,
                                                                      LLM_MODEL=LLM_NAME)
        print(single_response, completion_tokens)
    except Exception as e:
        print(e)
        single_response = "API Request Error"
        completion_tokens = 0.0

    return q_id, single_response, int(completion_tokens) * _get_price_per_1m_tokens(LLM_NAME)


def check_llm_name(target_llm, api_base=""):
    target_llm = target_llm.strip().lower()
    TAU = 0
    LLM_NAME = ""
    if "gemini" in target_llm:
        # Support exact Gemini model IDs (e.g. gemini-2.5-flash-lite, gemini-3.1-pro-preview)
        # as well as short tier aliases (e.g. gemini-flash-lite, gemini-flash, gemini-pro)
        if target_llm.startswith("gemini-") and any(ch.isdigit() for ch in target_llm):
            LLM_NAME = target_llm
        elif "lite" in target_llm:
            LLM_NAME = GEMINI_TIER_MODELS["lite"]
        elif "pro" in target_llm:
            LLM_NAME = GEMINI_TIER_MODELS["pro"]
        elif "flash" in target_llm:
            LLM_NAME = GEMINI_TIER_MODELS["flash"]
        else:
            LLM_NAME = GEMINI_TIER_MODELS["flash"]
    elif "gemma-3" in target_llm:
        LLM_NAME = target_llm
    elif "qwen" in target_llm:
        LLM_NAME = "qwen/qwen2.5-7b-instruct"
    elif "palmyra" in target_llm or "creative" in target_llm:
        LLM_NAME = "writer/palmyra-creative-122b"
    elif "llama" in target_llm:
        if "70b" in target_llm:
            LLM_NAME = "meta/llama-3.1-70b-instruct"
        elif "51b" in target_llm:
            LLM_NAME = "nvidia/llama-3.1-nemotron-51b-instruct"
        elif "49b" in target_llm:
            LLM_NAME = "nvidia/llama-3.3-nemotron-super-49b-v1"
        elif "8b" in target_llm:
            if "chatqa" in target_llm:
                LLM_NAME = "nvidia/llama3-chatqa-1.5-8b"
            else:
                LLM_NAME = "meta/llama-3.1-8b-instruct"
        else:
            # print("!!!!!!!!!!!LLM Name Error!!!!!!!!!!!", target_llm)
            LLM_NAME = ""
    elif "mistral" in target_llm:
        LLM_NAME = "mistralai/mistral-7b-instruct-v0.3"
    elif "mixtral" in target_llm:
        LLM_NAME = "mistralai/mixtral-8x22b-instruct-v0.1"
    elif "granite" in target_llm:
        LLM_NAME = "ibm/granite-3.0-8b-instruct"
    elif "gemma" in target_llm:
        LLM_NAME = "google/gemma-2-27b-it"
        TAU = 0.1
    else:
        # print("!!!!!!!!!!!LLM Name Error!!!!!!!!!!!", target_llm)
        LLM_NAME = ""

    # When calling Google's Gemini API endpoint with a pretrained router that emits
    # legacy NIM model names, map each model to its corresponding Gemini tier.
    if is_gemini_api(api_base) and LLM_NAME in LEGACY_TO_GEMINI_TIER:
        tier = LEGACY_TO_GEMINI_TIER[LLM_NAME]
        LLM_NAME = GEMINI_TIER_MODELS[tier]
        TAU = 0

    return LLM_NAME, TAU


def access_routing_pool(queries, api_base, api_key):
    task_args = []
    for q_id, single_query in enumerate(queries):
        if ":" not in single_query:
            LLM_NAME, TAU, query_text = "", 0, single_query.strip()
        else:
            target_llm, query_text = single_query.split(":", 1)
            target_llm = target_llm.strip().lower()
            query_text = query_text.strip()
            LLM_NAME, TAU = check_llm_name(target_llm=target_llm, api_base=api_base)
        task_args.append((q_id, query_text, TAU, LLM_NAME, api_base, api_key))

    ret = []
    with ThreadPool(10) as p:
        for r in tqdm(p.imap_unordered(request_task, task_args), total=len(task_args), desc="Processing", ncols=100):
            ret.append(r)

    ret.sort(key=lambda x: x[0], reverse=False)
    resp = []
    completion_tokens_list = []
    for _, response, completion_tokens in ret:
        resp.append(response)
        completion_tokens_list.append(completion_tokens)

    return {"result": resp, "completion_tokens_list": completion_tokens_list}
