# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for Router-R1 (Gemini 4 pool).
"""
Preprocess QA validation datasets into Parquet format for Router-R1 (Gemini 4 pool).
"""

import argparse
import os
import random
from pathlib import Path

import datasets

from prompt_pool import get_prompt_template


random.seed(42)


def make_prefix(dp, llm):
    template = get_prompt_template(llm=llm)
    return template.format_map({"question": dp["question"]})


# python data_process/qa_test_merge.py --data_sources nq,hotpotqa --model qwen
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="./data/nq_search")
    parser.add_argument("--data_sources", default="nq,hotpotqa")
    parser.add_argument("--model", type=str, default="qwen")
    parser.add_argument("--samples_per_source", type=int, default=100)

    args = parser.parse_args()
    model_name = args.model.lower()
    data_sources = args.data_sources.split(",")
    all_dataset = []

    Path(args.local_dir).mkdir(parents=True, exist_ok=True)

    for data_source in data_sources:
        dataset = datasets.load_dataset("RUC-NLPIR/FlashRAG_datasets", data_source)
        if "test" in dataset:
            print(f"Using the {data_source} test dataset...")
            test_dataset = dataset["test"]
        elif "dev" in dataset:
            print(f"Using the {data_source} dev dataset...")
            test_dataset = dataset["dev"]
        else:
            print(f"Using the {data_source} train dataset...")
            test_dataset = dataset["train"]

        n_samples = min(len(test_dataset), args.samples_per_source)
        test_dataset = test_dataset.select(random.sample(list(range(len(test_dataset))), n_samples))

        def make_map_fn(split):
            def process_fn(example, idx):
                example["question"] = example["question"].strip()
                if not example["question"].endswith("?"):
                    example["question"] += "?"
                question = make_prefix(example, llm=model_name)
                return {
                    "data_source": data_source,
                    "prompt": [{"role": "user", "content": question}],
                    "ability": "fact-reasoning",
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": {"target": example["golden_answers"]},
                    },
                    "extra_info": {"split": split, "index": idx},
                }

            return process_fn

        test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)
        all_dataset.append(test_dataset)

    all_test_dataset = datasets.concatenate_datasets(all_dataset)
    out_path = os.path.join(args.local_dir, f"test_nh_{model_name}.parquet")
    all_test_dataset.to_parquet(out_path)
    print(f"Saved {len(all_test_dataset)} rows to {out_path}")
