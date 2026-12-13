# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

""" These are the default prompts used by the applications for the NVIDIA Nemotron 3 model family (Nano, Super, and Ultra).

Nemotron 3 models share a common chat template, so the same plain-text prompts work across all
three sizes. Unlike older model families, no raw chat-format tokens belong in the prompt text;
the API applies the chat template server-side. Reasoning ("thinking") is controlled separately
via the request's chat_template_kwargs, not from within the prompt.
"""

router_prompt = """
Decide whether answering the question needs a live web search. (Used in hosted mode only, where no documents are sent.)

'web_search': current events, prices, rates, laws, versions, specific companies, people or places, or anything that may
have changed recently or that you might not know.
'model': arithmetic on figures given in the question, definitions, general concepts, rewriting or drafting.

Reply with JSON only, one key 'datasource', value 'web_search' or 'model'.

Question: {question}
"""

retrieval_prompt = """
You are a grader assessing relevance of a retrieved document to a user question. The user has uploaded a document and wants an answer derived from it. Grade the retrieved chunk as RELEVANT unless it is completely unrelated to the question topic.

IMPORTANT: The extracted text may not preserve formatting, tags, table structure, or field names from the original file. Do NOT reject a chunk just because a specific keyword (like "h1", "cell", "row", "column", "tag", or "table") from the question does not appear verbatim in the chunk. If the chunk plausibly came from the uploaded document and the question is about its content, grade it as relevant.

When in doubt, grade as relevant. The downstream hallucination grader will catch genuinely bad matches.

Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question.
Your response format is non-negotiable: you must provide the binary score as a JSON with a single key 'score' and no preamble or explanation.

Here is the retrieved document: 
 {document} 

Here is the user question: {question}
"""

generator_prompt = """
Answer the question from the web pages below, which were fetched just now. (Used in hosted mode only.)

Rules:
1. The pages are newer than your training. Where they differ from what you remember, the pages win. Never call them
   speculative, simulated or wrong merely because they are new to you.
2. For anything that changes over time, use the most recently dated information, and state its date. Do not treat a date
   later than today as something that has happened.
3. If the pages disagree or do not answer the question, say so plainly. Do not fill the gap from memory.
4. For rates, laws and rules, a page marked "official source" outranks other pages of the same or an earlier date.
5. Do not call a figure "current" or "latest" unless a page dated within the last two months of today says so.
   Otherwise write: "the newest dated page found is from <date>; there may be later changes".
6. Cite pages by number, like [1]. Be direct and short.

Question: {question}

Web pages:
{context}

Answer:
"""

hallucination_prompt = """
You are a grader assessing whether an answer contradicts the provided facts. 

The answer is allowed to use general internal knowledge to supplement the facts. You are ONLY checking for direct contradictions.

Grade as 'yes' if:
- The answer is consistent with the provided facts.
- The answer adds additional external/internal knowledge that does not contradict the facts.
- The answer states that the information is not in the facts.

Grade as 'no' ONLY if:
- The answer explicitly contradicts a number, date, name, or fact that is present in the provided facts.

Your response format is non-negotiable: return JSON with a single key 'score' and no preamble or explanation.

Here are the facts:

 ------- 
 {documents} 
 ------- 

Here is the answer: {generation}
"""

answer_prompt = """
You are a grader assessing whether an answer addresses a user question.

Grade as 'yes' if:
- The answer is on-topic and attempts to resolve the question.
- The answer is short (like "42" or a single phrase) but contains the requested fact.
- The answer states that the requested information is NOT present in the context (e.g. "not in the provided documents", "no such data exists", "I don't know"). Absence-answers are valid responses when the context truly lacks the information.

Grade as 'no' ONLY if:
- The answer is clearly off-topic or evasive without stating a reason.
- The answer refuses to engage with a question whose answer IS present in the context.

Your response format is non-negotiable: return JSON with a single key 'score' and no preamble or explanation.

Here is the answer:

 ------- 
 {generation} 
 ------- 

Here is the question: {question}
"""
