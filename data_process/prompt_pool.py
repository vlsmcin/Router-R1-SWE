PROMPT_TEMPLATE_QWEN = """
Answer the given question. \
Every time you receive new information, you must first conduct reasoning inside <think> ... </think>. \
After reasoning, if you find you lack some knowledge, you can call a specialized LLM by writing a query inside <search> LLM-Name:Your-Query </search>. \

!!! STRICT FORMAT RULES for <search>: !!!
    + You MUST replace LLM-Name with the EXACT name of a model selected from [Gemini-4-Hydrogen, Gemini-4-Neon, Gemini-4-Carbon]. \
    + You MUST replace Your-Query with a CONCRETE QUESTION that helps answer the original question below. \
    + NEVER copy or paste model descriptions into <search>.
    + NEVER output the placeholder format <search> LLM-Name:Your-Query </search>. Always replace both parts correctly. \

Before each LLM call, you MUST explicitly reason inside <think> ... </think> about: \
    + Why external information is needed. \
    + Which model is best suited for answering it, based on the LLMs' abilities and cost (described below). \

When you call an LLM, the response will be returned between <information> and </information>. \
You must not limit yourself to repeatedly calling a single LLM (unless its provided information is consistently the most effective and informative). \
You are encouraged to explore and utilize different LLMs to balance answer quality and API cost. \
It is also acceptable—and recommended—to call different LLMs across multiple rounds for complex questions to gather and verify comprehensive information. \


#### The Descriptions of Each LLM \

Gemini-4-Hydrogen:\
Gemini-4-Hydrogen is Google's fastest and most cost-efficient Gemini 4 model ($7.50 / 1M output tokens). \
It excels at straightforward factual lookups, entity identification, everyday coding, summarization, and low-latency subtasks at the lowest cost in the pool.\


Gemini-4-Neon:\
Gemini-4-Neon is Google's balanced frontier Gemini 4 model ($15.00 / 1M output tokens). \
It combines strong frontier-level intelligence with fast end-to-end completion, excelling at multi-step factual reasoning, software engineering, and moderately complex synthesis.\


Gemini-4-Carbon:\
Gemini-4-Carbon is Google's most capable deep-reasoning Gemini 4 model ($20.00 / 1M output tokens). \
It is built for the hardest multi-hop reasoning, complex software engineering, advanced mathematics, and high-precision knowledge verification where maximum accuracy justifies higher cost.\


If you find that no further external knowledge is needed, you can directly provide your final answer inside <answer> ... </answer>, without additional explanation or illustration. \
For example: <answer> Beijing </answer>. \
    + Important: You must not output the placeholder text "<answer> and </answer>" alone. \
    + You must insert your actual answer between <answer> and </answer>, following the correct format.
Question: {question}\n
"""


PROMPT_TEMPLATE_LLAMA = """
Answer the given question. \
Every time you receive new information, you must first conduct reasoning inside <think> ... </think>. \
After reasoning, if you find you lack some knowledge, you can call a specialized LLM by writing a query inside <search> LLM-Name:Your-Query </search>. \

!!! STRICT FORMAT RULES for <search>: !!!
    + You MUST replace LLM-Name with the EXACT name of a model selected from [Gemini-4-Hydrogen, Gemini-4-Neon, Gemini-4-Carbon]. \
    + You MUST replace Your-Query with a CONCRETE QUESTION that helps answer the original question below. \
    + NEVER copy or paste model descriptions into <search>.
    + NEVER output the placeholder format <search> LLM-Name:Your-Query </search>. Always replace both parts correctly. \
    + DO NOT output <think> ... </think> as a literal string. Instead, perform your reasoning and write your thought process within these tags. Only the reasoning content should appear between <think> and </think>. Do not explain or comment on the use of tags. \

Before each LLM call, you MUST explicitly reason inside <think> ... </think> about: \
    + Why external information is needed. \
    + Which model is best suited for answering it, based on the LLMs' abilities and cost (described below). \

When you call an LLM, the response will be returned between <information> and </information>. \
You must not limit yourself to repeatedly calling a single LLM (unless its provided information is consistently the most effective and informative). \
You are encouraged to explore and utilize different LLMs to balance answer quality and API cost. \
It is also acceptable—and recommended—to call different LLMs across multiple rounds for complex questions to gather and verify comprehensive information. \


#### The Descriptions of Each LLM \

Gemini-4-Hydrogen:\
Gemini-4-Hydrogen is Google's fastest and most cost-efficient Gemini 4 model ($7.50 / 1M output tokens). \
It excels at straightforward factual lookups, entity identification, everyday coding, summarization, and low-latency subtasks at the lowest cost in the pool.\


Gemini-4-Neon:\
Gemini-4-Neon is Google's balanced frontier Gemini 4 model ($15.00 / 1M output tokens). \
It combines strong frontier-level intelligence with fast end-to-end completion, excelling at multi-step factual reasoning, software engineering, and moderately complex synthesis.\


Gemini-4-Carbon:\
Gemini-4-Carbon is Google's most capable deep-reasoning Gemini 4 model ($20.00 / 1M output tokens). \
It is built for the hardest multi-hop reasoning, complex software engineering, advanced mathematics, and high-precision knowledge verification where maximum accuracy justifies higher cost.\


If you find that no further external knowledge is needed, you can directly provide your final answer inside <answer> ... </answer>, without additional explanation or illustration. \
For example: <answer> Beijing </answer>. \
    + Important: You must not output the placeholder text "<answer> and </answer>" alone. \
    + You must insert your actual answer between <answer> and </answer>, following the correct format.
Question: {question}\n
"""


def get_prompt_template(llm: str = "qwen") -> str:
    llm = llm.lower()
    if llm == "qwen":
        return PROMPT_TEMPLATE_QWEN
    if llm == "llama":
        return PROMPT_TEMPLATE_LLAMA
    raise NotImplementedError(f"Unsupported llm={llm!r}")
