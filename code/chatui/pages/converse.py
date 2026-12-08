# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

### This module contains the chatui gui for having a conversation. ###

import functools
from typing import Any, Dict, List, Tuple, Union

import gradio as gr
import shutil
import os
import subprocess
import time
import sys
import requests
import json
import warnings
warnings.filterwarnings("ignore", message=".*type is unknown.*")

from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError 

from requests.exceptions import HTTPError
import traceback


from chatui.utils.error_messages import QUERY_ERROR_MESSAGES
from chatui.utils.graph import TavilyAPIError

# UI names and labels
SELF_HOSTED_TAB_NAME = "Self-Hosted Endpoint"
HOST_NAME = "Local NIM or Remote IP/Hostname"
HOST_PORT = "Host Port"
HOST_MODEL = "Model Name"


# Set recursion limit 
DEFAULT_RECURSION_LIMIT = 10
RECURSION_LIMIT = int(os.getenv("RECURSION_LIMIT", DEFAULT_RECURSION_LIMIT))


# Local Ollama inference configuration.
_UPLOADED_FILES = []
LOCAL_LLM_ENABLED = os.getenv("LOCAL_LLM_ENABLED", "true").lower() in {
    "1", "true", "yes", "on"
}
LOCAL_LLM_HOST = os.getenv("LOCAL_LLM_HOST", "host.docker.internal")
LOCAL_LLM_PORT = os.getenv("LOCAL_LLM_PORT", "11434")
# Defaults for every role (router, graders, generator). Override with env vars.
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "qwen4-wb:latest")
LOCAL_GRADER_MODEL = os.getenv("LOCAL_GRADER_MODEL", LOCAL_LLM_MODEL)

# List of local Ollama models for the dropdown
_FALLBACK_LOCAL_MODELS = ["qwen4-wb:latest", "qwen3.5:9b", "gemma4:12b", "alpha-route:latest"]
# Models hidden from the dropdown (duplicates of a tuned variant).
# qwen4:35b-a3b has the same weights as qwen4-wb:latest, which adds tuned settings.
HIDDEN_LOCAL_MODELS = {"qwen4:35b-a3b"}


def _fetch_local_models():
    """Ask Ollama which models are installed (embedding models excluded).
    Falls back to a static list if Ollama is unreachable."""
    try:
        r = requests.get(f"http://{LOCAL_LLM_HOST}:{LOCAL_LLM_PORT}/api/tags", timeout=5)
        r.raise_for_status()
        names = [m["name"] for m in r.json().get("models", [])
                 if "embed" not in m["name"].lower()
                 and m["name"] not in HIDDEN_LOCAL_MODELS]
        if names:
            print(f"[Models] {len(names)} model(s) read from Ollama: {names}")
            return sorted(names)
    except Exception as e:
        print(f"[Models] Could not read Ollama model list ({e}); using fallback list.")
    return list(_FALLBACK_LOCAL_MODELS)


LOCAL_MODELS = _fetch_local_models()
if LOCAL_LLM_MODEL not in LOCAL_MODELS:
    LOCAL_MODELS.insert(0, LOCAL_LLM_MODEL)


# Model identifiers with prefix
NANO = "nvidia/nemotron-3-nano-30b-a3b"
SUPER = "nvidia/llama-3.1-nemotron-70b-instruct"
GENERATOR_MODEL = "nvidia/llama-3.1-nemotron-70b-instruct"
ULTRA = "nvidia/nemotron-3-ultra-550b-a55b"

# check if the internal API is set
INTERNAL_API = os.getenv('INTERNAL_API', 'no')

# Modify model identifiers (to use the internal endpoints if that variable is set).
if INTERNAL_API == 'yes':
    NANO = 'nvdev/nvidia/nemotron-3-nano-30b-a3b'
    SUPER = 'nvdev/nvidia/nemotron-3-super-120b-a12b'
    ULTRA = 'nvdev/nvidia/nemotron-3-ultra-550b-a55b'

# URLs for default example docs for the RAG.
doc_links = (
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/overview/introduction.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/overview/desktop-app.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/overview/command-line-interface.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/install/installation-overview.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/install/desktop-app-install.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/install/full-local-install.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/install/remote-install.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/install/uninstall.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/install/update.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/overview/onboarding-project.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/concepts/project-concept.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/concepts/location-concept.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/concepts/single-container-concept.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/concepts/compose-concept.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/concepts/application-concept.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/concepts/versioning-concept.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/concepts/understand-project-specification.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/projects/create-clone-publish.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/projects/file-browser.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/projects/deep-linking.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/projects/versioning.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/add-existing-location.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/add-brev.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/ides/vs-code.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/ides/cursor.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/ides/windsurf.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/environments/package-management.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/environments/prebuild-script.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/environments/postbuild-script.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/environments/runtime-configuration.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/environments/hardware.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/environments/multi-container.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/integrations/github-gitlab.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/integrations/self-hosted-gitlab.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/integrations/nvidia-integrations.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/app-sharing.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/use-custom-container.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/how-to/convert-repo.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/applications-reference.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/user-interface/desktop-app.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/user-interface/cli.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/glossary.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/projects/runtime-configuration-reference.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/projects/hardware-reference.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/projects/custom-container.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/projects/compose-reference.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/projects/compose-patterns-reference.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/projects/spec.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/projects/base-environments.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/remote-locations.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/workbench-application/components.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/workbench-application/settings.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/workbench-application/customize-the-ui.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/workbench-application/runtimes.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/workbench-application/customca.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/workbench-application/proxy.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/support-matrix.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/versioning/git-configuration-reference.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/windows-full-local-reference.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/troubleshooting/troubleshooting.html",
    "https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/troubleshooting/logging.html",
)
EXAMPLE_LINKS_LEN = 10

EXAMPLE_LINKS = "\n".join(doc_links)

from chatui import assets, chat_client
from chatui.prompts import prompts_nemotron
from chatui.utils import compile, database, logger, gpu_compatibility

from langgraph.graph import END, StateGraph

PATH = "/"
TITLE = "Agentic RAG: Chat UI"
OUTPUT_TOKENS = 250
MAX_DOCS = 5

### Load in CSS here for components that need custom styling. ###

_LOCAL_CSS = """
#contextbox {
    overflow-y: scroll !important;
    max-height: 400px;
}

#params .tabs {
    display: flex;
    flex-direction: column;
    flex-grow: 1;
}
#params .tabitem[style="display: block;"] {
    flex-grow: 1;
    display: flex !important;
}
#params .gap {
    flex-grow: 1;
}
#params .form {
    flex-grow: 1 !important;
}
#params .form > :last-child{
    flex-grow: 1;
}
#accordion {
}
#rag-inputs .svelte-1gfkn6j .svelte-s1r2yt .svelte-cmf5ev {
    color: #76b900 !important;
}
.mode-banner {
    font-size: 1.05rem;
    font-weight: 500;
    background-color: #f0f4f8;
    padding: 0.5em 0.75em;
    border-left: 2px solid #76b900;
    margin-bottom: 0.5em;
    border-radius: 2px;
}
"""

sys.stdout = logger.Logger("/project/code/output.log")

# V1.6: Fetch available chat models from NGC API at runtime
def fetch_ngc_models() -> list:
    """Fetch the current list of chat-capable models from NGC."""
    api_key = os.getenv("NVIDIA_API_KEY", "")
    fallback = [
        "nvidia/nemotron-3-super-120b-a12b",
        "nvidia/nemotron-3-ultra-550b-a55b",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
    ]
    if not api_key:
        print("[NGC] No NVIDIA_API_KEY set, using fallback list.")
        return fallback

    skip_keywords = [
        "embed", "clip", "parse", "reward", "safety", "guard",
        "detector", "calibration", "recurrentgemma", "deplot",
        "kosmos", "vila", "neva", "diffusion", "synthetic",
        "vision", "starcoder2", "palmyra", "riva-translate",
        "nemoguard", "content-safety", "nemoretriever", "nemotron-parse",
    ]

    try:
        resp = requests.get(
            "https://integrate.api.nvidia.com/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()

        models = sorted(
            m["id"] for m in data.get("data", [])
            if not any(kw in m["id"].lower() for kw in skip_keywords)
        )
        print(f"[NGC] Auto-fetched {len(models)} chat models.")
        return models if models else fallback

    except Exception as e:
        print(f"[NGC] Model fetch failed: {e}. Using fallback.")
        return fallback

# V1.7: Detect reasoning models that break JSON parsers
REASONING_KEYWORDS = ["reasoning", "omni", "deepseek-r1", "-think"]

def is_reasoning_model(model_name: str) -> bool:
    """Detect models that may return content=null with reasoning_content,
    which breaks the JSON parsers used by Router and Graders."""
    name = model_name.lower()
    return any(kw in name for kw in REASONING_KEYWORDS)

# V2.0: Analyze images via remote NGC vision model
# V2.1: Local audio transcription via faster-whisper
_WHISPER_MODEL_CACHE = {}

def _get_whisper_model():
    """Load (and cache) the faster-whisper small model on GPU."""
    if "small" not in _WHISPER_MODEL_CACHE:
        from faster_whisper import WhisperModel
        print("[Whisper] Loading 'small' model on CUDA (this may take a moment)...")
        _WHISPER_MODEL_CACHE["small"] = WhisperModel("small", device="cuda", compute_type="float16")
        print("[Whisper] Model loaded.")
    return _WHISPER_MODEL_CACHE["small"]


def _transcribe_audio_with_whisper(audio_path: str, language: str = "en") -> str:
    """Transcribe an audio file locally using faster-whisper."""
    try:
        model = _get_whisper_model()
        segments, info = model.transcribe(audio_path, language=language, beam_size=5)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text if text else "(no speech detected)"
    except Exception as e:
        return f"[Audio transcription failed: {e}]"


def _analyze_image_with_vlm(image_path: str, question: str) -> str:
    """Send an image to a remote VLM for analysis."""
    import base64
    api_key = os.getenv("NVIDIA_API_KEY", "")
    if not api_key:
        return "NVIDIA_API_KEY not set. Cannot analyze image."

    try:
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        return f"Could not read image file: {e}"

    ext = os.path.splitext(image_path)[1].lower()
    mime_map = {
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp",
    }
    mime = mime_map.get(ext, "image/jpeg")

    payload = {
        "model": "meta/llama-3.2-11b-vision-instruct",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": question or "Describe this image in detail."},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
            ],
        }],
        "max_tokens": 1024,
    }

    try:
        resp = requests.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=90,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"VLM call failed: {e}"

def build_page(client: chat_client.ChatClient) -> gr.Blocks:
    """
    Build the gradio page to be mounted in the frame.
    
    Parameters: 
        client (chat_client.ChatClient): The chat client running the application. 
    
    Returns:
        page (gr.Blocks): A Gradio page.
    """
    kui_theme, kui_styles = assets.load_theme("kaizen")
    
    """ Compile the agentic graph. """
    
    workflow = compile.compile_graph()
    app = workflow.compile()

    """ List of currently supported models. """
    
    # V1.6: Auto-fetch the latest available NGC models
    model_list = fetch_ngc_models()
        # V1.7: Filter reasoning models out of Router/Grader dropdowns
    model_list_non_reasoning = [m for m in model_list if not is_reasoning_model(m)]
    with gr.Blocks(title="Agentic RAG: Enterprise Consultant", css=open("/project/code/chatui/static/style.css").read()) as page:
        gr.Markdown(f"# {TITLE}")

        """ Keep state of which queries need to use NIMs vs API Endpoints. """
        
        router_use_nim = gr.State(LOCAL_LLM_ENABLED)
        retrieval_use_nim = gr.State(LOCAL_LLM_ENABLED)
        generator_use_nim = gr.State(LOCAL_LLM_ENABLED)
        hallucination_use_nim = gr.State(LOCAL_LLM_ENABLED)
        answer_use_nim = gr.State(LOCAL_LLM_ENABLED)

        """ Build the Chat Application. """
        
        with gr.Row(equal_height=True):

            # Left Column will display the chatbot
            with gr.Column(scale=16, min_width=350):

                # Main chatbot panel. 
                with gr.Row(equal_height=True):
                    with gr.Column(min_width=350):
                        chatbot = gr.Chatbot(show_label=False, height=500)

                # V1.7: Mode selector toggle
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1, min_width=200):
                        mode_selector = gr.Dropdown(
                            choices=["🌐 Remote (NGC)", "💻 Local (Ollama)"],
                            value="💻 Local (Ollama)" if LOCAL_LLM_ENABLED else "🌐 Remote (NGC)",
                            label="Mode",
                            interactive=True,
                        )
                    with gr.Column(scale=3, min_width=300):
                        mode_banner = gr.Markdown(
                            value="💻 **Current Mode: Local (Ollama)**" if LOCAL_LLM_ENABLED else "🌐 **Current Mode: Remote (NGC)**",
                            elem_classes=["mode-banner"],
                        )

                # Message box for user input
                with gr.Row(equal_height=True):
                    with gr.Column(scale=3, min_width=450):
                        msg = gr.MultimodalTextbox(
                            show_label=False,
                            placeholder="Enter text or attach a prompt (.md), image, or audio...",
                            file_types=["image", "audio", ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".md", ".txt"],
                            file_count="multiple",
                            container=False,
                            interactive=True,
                        )

                    with gr.Column(scale=1, min_width=150):
                        _ = gr.ClearButton([msg, chatbot], value="Clear Chat History")

                # Download Report Row
                with gr.Row():
                    download_file = gr.File(label="Download Latest Report", interactive=False)

                # Sample questions that users can click on to use
                with gr.Row(equal_height=True):
                    sample_query_1 = gr.Button("How do I add the GitHub integration using OAuth?", variant="secondary", size="sm", interactive=True)
                    sample_query_2 = gr.Button("How do I fix an inaccessible remote Location?", variant="secondary", size="sm", interactive=True)
                
                with gr.Row(equal_height=True):
                    sample_query_3 = gr.Button("What are the NVIDIA-provided default base environments?", variant="secondary", size="sm", interactive=True)
                    sample_query_4 = gr.Button("How do I create a support bundle for troubleshooting?", variant="secondary", size="sm", interactive=True)
            
            # Hidden column to be rendered when the user collapses all settings.
            with gr.Column(scale=1, min_width=100, visible=False) as hidden_settings_column:
                show_settings = gr.Button(value="< Expand", size="sm")
            
            # Right column to display all relevant settings
            with gr.Column(scale=12, min_width=350) as settings_column:
                with gr.Tabs(selected=0) as settings_tabs:

                    with gr.TabItem("Quickstart", id=0) as instructions_tab:
                        
                        # Diagram of the agentic websearch RAG workflow
                        with gr.Row():
                            agentic_flow = gr.Image("/project/code/chatui/static/agentic-flow.png", 
                                                    show_label=False,
                                                    show_download_button=False,
                                                    interactive=False)

                        with gr.Column():
                            step_1_btn = gr.Button("Step 1: Submit a sample query", elem_id="rag-inputs")
                            step_1 = gr.Markdown(
                                """
                                ### Purpose: Generate and evaluate a generic response&nbsp;<ins>without</ins>&nbsp;RAG

                                * Ensure both ``NVIDIA_API_KEY`` and ``TAVILY_API_KEY`` are configured in AI Workbench.
                                * Select a sample query from the chatbot on the left-hand side of the window.
                                * Wait for the response to generate and evaluate the relevance of the response.
                                """,
                                visible=True
                            )

                            step_2_btn = gr.Button("Step 2: Upload the sample dataset", elem_id="rag-inputs")
                            step_2 = gr.Markdown(
                                """
                                ### Purpose: Populate the RAG database with useful context to augment responses

                                * Select the **Documents** tab on the right-hand side of the browser window.
                                * Select **Add to Context** under the sample webpage dataset.
                                * Wait for the upload to complete.
                                """,
                                visible=False
                            )

                            step_3_btn = gr.Button("Step 3: Resubmit the sample query", elem_id="rag-inputs")
                            step_3 = gr.Markdown(
                                """
                                ### Purpose: Generate and evaluate a generic response&nbsp;<ins>with</ins>&nbsp;added RAG context

                                * Select the same sample query from Step 1.
                                * Wait for the response to generate and evaluate the relevance of the response.
                                """,
                                visible=False
                            )

                            step_4_btn = gr.Button("Step 4: Monitor the results", elem_id="rag-inputs")
                            step_4 = gr.Markdown(
                                """
                                ### Purpose: Understand the actions the agent takes in generating responses

                                * Select the **Monitor** tab on the right-hand side of the browser window.
                                * Take a look at the actions taken by the agent under **Actions Console**.
                                * Take a look at the latest response generation details under **Response Trace**.
                                """,
                                visible=False
                            )

                            step_5_btn = gr.Button("Step 5: Next steps", elem_id="rag-inputs")
                            step_5 = gr.Markdown(
                                """
                                ### Purpose: Customize the project to your own documents and datasets

                                * To customize, clear out the database and upload your own data under **Documents**.
                                * Configure the **Router Prompt** to your RAG topic(s) under the **Models** tab.
                                * Submit a custom query to the RAG agent and evaluate the response.
                                """,
                                visible=False
                            )


                    # Settings for each component model of the agentic workflow
                    with gr.TabItem("Models", id=1) as agent_settings:
                            gr.Markdown(
                                        """
                                        ##### Use the Models tab to configure individual model components
                                        - Click a component below (e.g. Router) and select API or NIM 
                                        - For APIs, select the model from the dropdown
                                        - For self-hosted endpoints, see instructions [here](https://github.com/nv-twhitehouse/workbench-example-agentic-rag/blob/twhitehouse/april-16/agentic-rag-docs/self-host.md)
                                        - (optional) Customize component behavior by changing the prompts
                                        """
                            )
                            gr.HTML('<hr style="border:1px solid #ccc; margin: 10px 0;">')
                                    
                            ########################
                            ##### ROUTER MODEL #####
                            ########################
                            router_btn = gr.Button("Router", variant="sm")
                            with gr.Group(visible=False) as group_router:
                                with gr.Tabs(selected=(1 if LOCAL_LLM_ENABLED else 0)) as router_tabs:
                                    with gr.TabItem("API Endpoints", id=0) as router_api:
                                        router_mode_banner = gr.Markdown(value="💻 **Using API Endpoint**", elem_classes=["mode-banner"])
                                        model_router = gr.Dropdown(model_list_non_reasoning, 
                                                                value=SUPER,
                                                                label="Select a Model",
                                                                elem_id="rag-inputs", 
                                                                interactive=True)
                                        
                                    with gr.TabItem(SELF_HOSTED_TAB_NAME, id=1) as router_nim:
                                        # with gr.Row():
                                        #     nim_router_gpu_type = gr.Dropdown(
                                        #         choices=gpu_compatibility.get_gpu_types(),
                                        #         label="GPU Type",
                                        #         info="Select your GPU type",
                                        #         elem_id="rag-inputs",
                                        #         scale=2
                                        #     )
                                        #     nim_router_gpu_count = gr.Dropdown(
                                        #         choices=[],
                                        #         label="Number of GPUs",
                                        #         info="Select number of GPUs",
                                        #         elem_id="rag-inputs",
                                        #         scale=1,
                                        #         interactive=False
                                        #     )
                                        
                                        with gr.Row():
                                            nim_router_ip = gr.Textbox(
                                                value = LOCAL_LLM_HOST,
                                                label=HOST_NAME,
                                                info="Local microservice OR IP address running a remote microservice",
                                                elem_id="rag-inputs",
                                                scale=2
                                            )
                                            nim_router_port = gr.Textbox(
                                                value = LOCAL_LLM_PORT,
                                                placeholder="8000",
                                                label=HOST_PORT,
                                                info="Optional, (default: 8000)",
                                                elem_id="rag-inputs",
                                                scale=1
                                            )
                                        nim_router_id = gr.Dropdown(
                                            choices=LOCAL_MODELS,
                                            value=LOCAL_GRADER_MODEL,
                                            label=HOST_MODEL,
                                            info="Select a local Ollama model",
                                            elem_id="rag-inputs",
                                            interactive=True
                                        )

                                        # Add warning box for compatibility issues
                                        nim_router_warning = gr.Markdown(visible=False, value="")

                                    with gr.TabItem("Hide", id=2) as router_hide:
                                        gr.Markdown("")

                                with gr.Accordion("Configure the Router Prompt", 
                                                elem_id="rag-inputs", open=False) as accordion_router:
                                    prompt_router = gr.Textbox(value=prompts_nemotron.router_prompt,
                                                            lines=12,
                                                            show_label=False,
                                                            interactive=True)
        
                            ##################################
                            ##### RETRIEVAL GRADER MODEL #####
                            ##################################
                            retrieval_btn = gr.Button("Retrieval Grader", variant="sm")
                            with gr.Group(visible=False) as group_retrieval:
                                with gr.Tabs(selected=(1 if LOCAL_LLM_ENABLED else 0)) as retrieval_tabs:
                                    retrieval_mode_banner = gr.Markdown(value="💻 **Using API Endpoint**", elem_classes=["mode-banner"])

                                    with gr.TabItem("API Endpoints", id=0) as retrieval_api:
                                        model_retrieval = gr.Dropdown(model_list_non_reasoning, 
                                                                            value=SUPER,
                                                                            label="Select a Model",
                                                                            elem_id="rag-inputs", 
                                                                            interactive=True)
                                    with gr.TabItem(SELF_HOSTED_TAB_NAME, id=1) as retrieval_nim:
                                        # with gr.Row():
                                        #     nim_retrieval_gpu_type = gr.Dropdown(
                                        #         choices=gpu_compatibility.get_gpu_types(),
                                        #         label="GPU Type",
                                        #         info="Select your GPU type",
                                        #         elem_id="rag-inputs",
                                        #         scale=2
                                        #     )
                                        #     nim_retrieval_gpu_count = gr.Dropdown(
                                        #         choices=[],
                                        #         label="Number of GPUs",
                                        #         info="Select number of GPUs",
                                        #         elem_id="rag-inputs",
                                        #         scale=1,
                                        #         interactive=False
                                        #     )
                                        
                                        with gr.Row():
                                            nim_retrieval_ip = gr.Textbox(
                                                value = LOCAL_LLM_HOST,
                                                label=HOST_NAME,
                                                info="Local microservice OR IP address running a remote microservice",
                                                elem_id="rag-inputs",
                                                scale=2
                                            )
                                            nim_retrieval_port = gr.Textbox(
                                                value = LOCAL_LLM_PORT,
                                                placeholder="8000",
                                                label=HOST_PORT,
                                                info="Optional, (default: 8000)",
                                                elem_id="rag-inputs",
                                                scale=1
                                            )
                                        nim_retrieval_id = gr.Dropdown(
                                            choices=LOCAL_MODELS,
                                            value=LOCAL_GRADER_MODEL,
                                            label=HOST_MODEL,
                                            info="Select a local Ollama model",
                                            elem_id="rag-inputs",
                                            interactive=True
                                        )                                        

                                        # Add warning box for compatibility issues
                                        nim_retrieval_warning = gr.Markdown(visible=False, value="")

                                    with gr.TabItem("Hide", id=2) as retrieval_hide:
                                        gr.Markdown("")
                                
                                with gr.Accordion("Configure the Retrieval Grader Prompt", 
                                                elem_id="rag-inputs", open=False) as accordion_retrieval:
                                    prompt_retrieval = gr.Textbox(value=prompts_nemotron.retrieval_prompt,
                                                                        lines=21,
                                                                        show_label=False,
                                                                        interactive=True)
        
                            ###########################
                            ##### GENERATOR MODEL #####
                            ###########################
                            generator_btn = gr.Button("Generator", variant="sm")
                            with gr.Group(visible=False) as group_generator:
                                with gr.Tabs(selected=(1 if LOCAL_LLM_ENABLED else 0)) as generator_tabs:
                                    generator_mode_banner = gr.Markdown(value="💻 **Using API Endpoint**", elem_classes=["mode-banner"])
                                    with gr.TabItem("API Endpoints", id=0) as generator_api:
                                        model_generator = gr.Dropdown(model_list, 
                                                                    value=GENERATOR_MODEL,
                                                                    label="Select a Model",
                                                                    elem_id="rag-inputs", 
                                                                    interactive=True)
                                    with gr.TabItem(SELF_HOSTED_TAB_NAME, id=1) as generator_nim:
                                        # with gr.Row():
                                        #     nim_generator_gpu_type = gr.Dropdown(
                                        #         choices=gpu_compatibility.get_gpu_types(),
                                        #         label="GPU Type",
                                        #         info="Select your GPU type",
                                        #         elem_id="rag-inputs",
                                        #         scale=2
                                        #     )
                                        #     nim_generator_gpu_count = gr.Dropdown(
                                        #         choices=[],
                                        #         label="Number of GPUs",
                                        #         info="Select number of GPUs",
                                        #         elem_id="rag-inputs",
                                        #         scale=1,
                                        #         interactive=False
                                        #     )
                                        
                                        with gr.Row():
                                            nim_generator_ip = gr.Textbox(
                                                value = LOCAL_LLM_HOST,
                                                label=HOST_NAME,
                                                info="Local microservice OR IP address running a remote microservice",
                                                elem_id="rag-inputs",
                                                scale=2
                                            )
                                            nim_generator_port = gr.Textbox(
                                                value = LOCAL_LLM_PORT,
                                                placeholder="8000",
                                                label=HOST_PORT,
                                                info="Optional, (default: 8000)",
                                                elem_id="rag-inputs",
                                                scale=1
                                            )
                                        nim_generator_id = gr.Dropdown(
                                            choices=LOCAL_MODELS,
                                            value=LOCAL_LLM_MODEL,
                                            label=HOST_MODEL,
                                            info="Select a local Ollama model",
                                            elem_id="rag-inputs",
                                            interactive=True
                                        )

                                        # Add warning box for compatibility issues
                                        nim_generator_warning = gr.Markdown(visible=False, value="")

                                    with gr.TabItem("Hide", id=2) as generator_hide:
                                        gr.Markdown("")
                                
                                with gr.Accordion("Configure the Generator Prompt", 
                                                elem_id="rag-inputs", open=False) as accordion_generator:
                                    prompt_generator = gr.Textbox(value=prompts_nemotron.generator_prompt,
                                                            lines=15,
                                                            show_label=False,
                                                            interactive=True)
        
                            ######################################
                            ##### HALLUCINATION GRADER MODEL #####
                            ######################################
                            hallucination_btn = gr.Button("Hallucination Grader", variant="sm")
                            with gr.Group(visible=False) as group_hallucination:
                                with gr.Tabs(selected=(1 if LOCAL_LLM_ENABLED else 0)) as hallucination_tabs:
                                    hallucination_mode_banner = gr.Markdown(value="💻 **Using API Endpoint**", elem_classes=["mode-banner"])
                                    with gr.TabItem("API Endpoints", id=0) as hallucination_api:
                                        model_hallucination = gr.Dropdown(model_list_non_reasoning, 
                                                                                value=SUPER,
                                                                                label="Select a Model",
                                                                                elem_id="rag-inputs", 
                                                                                interactive=True)
                                    with gr.TabItem(SELF_HOSTED_TAB_NAME, id=1) as hallucination_nim:
                                        # with gr.Row():
                                        #     nim_hallucination_gpu_type = gr.Dropdown(
                                        #         choices=gpu_compatibility.get_gpu_types(),
                                        #         label="GPU Type",
                                        #         info="Select your GPU type",
                                        #         elem_id="rag-inputs",
                                        #         scale=2
                                        #     )
                                        #     nim_hallucination_gpu_count = gr.Dropdown(
                                        #         choices=[],
                                        #         label="Number of GPUs",
                                        #         info="Select number of GPUs",
                                        #         elem_id="rag-inputs",
                                        #         scale=1,
                                        #         interactive=False
                                        #     )
                                        
                                        with gr.Row():
                                            nim_hallucination_ip = gr.Textbox(
                                                value = LOCAL_LLM_HOST,
                                                label=HOST_NAME,
                                                info="Local microservice OR IP address running a remote microservice",
                                                elem_id="rag-inputs",
                                                scale=2
                                            )
                                            nim_hallucination_port = gr.Textbox(
                                                value = LOCAL_LLM_PORT,
                                                placeholder="8000",
                                                label=HOST_PORT,
                                                info="Optional, (default: 8000)",
                                                elem_id="rag-inputs",
                                                scale=1
                                            )
                                        nim_hallucination_id = gr.Dropdown(
                                            choices=LOCAL_MODELS,
                                            value=LOCAL_GRADER_MODEL,
                                            label=HOST_MODEL,
                                            info="Select a local Ollama model",
                                            elem_id="rag-inputs",
                                            interactive=True
                                        )

                                        # Add warning box for compatibility issues
                                        nim_hallucination_warning = gr.Markdown(visible=False, value="")

                                    with gr.TabItem("Hide", id=2) as hallucination_hide:
                                        gr.Markdown("")
                                
                                with gr.Accordion("Configure the Hallucination Prompt", 
                                                elem_id="rag-inputs", open=False) as accordion_hallucination:
                                    prompt_hallucination = gr.Textbox(value=prompts_nemotron.hallucination_prompt,
                                                                            lines=17,
                                                                            show_label=False,
                                                                            interactive=True)
        
                            ###############################
                            ##### ANSWER GRADER MODEL #####
                            ###############################
                            answer_btn = gr.Button("Answer Grader", variant="sm")
                            with gr.Group(visible=False) as group_answer:
                                with gr.Tabs(selected=(1 if LOCAL_LLM_ENABLED else 0)) as answer_tabs:
                                    answer_mode_banner = gr.Markdown(value="💻 **Using API Endpoint**", elem_classes=["mode-banner"])
                                    with gr.TabItem("API Endpoints", id=0) as answer_api:
                                        model_answer = gr.Dropdown(model_list_non_reasoning, 
                                                                        value=SUPER,
                                                                        elem_id="rag-inputs",
                                                                        label="Select a Model",
                                                                        interactive=True)
                                    with gr.TabItem(SELF_HOSTED_TAB_NAME, id=1) as answer_nim:
                                        # with gr.Row():
                                        #     nim_answer_gpu_type = gr.Dropdown(
                                        #         choices=gpu_compatibility.get_gpu_types(),
                                        #         label="GPU Type",
                                        #         info="Select your GPU type",
                                        #         elem_id="rag-inputs",
                                        #         scale=2
                                        #     )
                                        #     nim_answer_gpu_count = gr.Dropdown(
                                        #         choices=[],
                                        #         label="Number of GPUs",
                                        #         info="Select number of GPUs",
                                        #         elem_id="rag-inputs",
                                        #         scale=1,
                                        #         interactive=False
                                        #     )
                                        
                                        with gr.Row():
                                            nim_answer_ip = gr.Textbox(
                                                value = LOCAL_LLM_HOST,
                                                label=HOST_NAME,
                                                info="Local microservice OR IP address running a remote microservice",
                                                elem_id="rag-inputs",
                                                scale=2
                                            )
                                            nim_answer_port = gr.Textbox(
                                                value = LOCAL_LLM_PORT,
                                                placeholder="8000",
                                                label=HOST_PORT,
                                                info="Optional, (default: 8000)",
                                                elem_id="rag-inputs",
                                                scale=1
                                            )
                                        nim_answer_id = gr.Dropdown(
                                            choices=LOCAL_MODELS,
                                            value=LOCAL_GRADER_MODEL,
                                            label=HOST_MODEL,
                                            info="Select a local Ollama model",
                                            elem_id="rag-inputs",
                                            interactive=True
                                        )   

                                        # Add warning box for compatibility issues
                                        nim_answer_warning = gr.Markdown(visible=False, value="")

                                    with gr.TabItem("Hide", id=2) as answer_hide:
                                        gr.Markdown("")
                                        
                                with gr.Accordion("Configure the Answer Prompt", 
                                                elem_id="rag-inputs", open=False) as accordion_answer:
                                    prompt_answer = gr.Textbox(value=prompts_nemotron.answer_prompt,
                                                                    lines=17,
                                                                    show_label=False,
                                                                    interactive=True)
                        
                    # Third tab item is for uploading to and clearing the vector database
                    with gr.TabItem("Documents", id=2) as document_settings:
                        gr.Markdown(
                            """                            
                            ##### Use the Documents tab to create a RAG context
                            - Webpages: Enter URLs of webpages for the context
                            - Files: Use files (pdf, csv, .txt) for the context
                            - Add to Context: Add documents to the context. Context is stored until you clear it.
                            - Clear Context: Resets the context to empty
                            """
                            )
                        gr.HTML('<hr style="border:1px solid #ccc; margin: 10px 0;">')
                        with gr.Tabs(selected=0) as document_tabs:
                            with gr.TabItem("Webpages", id=0) as url_tab:
                                url_docs = gr.Textbox(value=EXAMPLE_LINKS,
                                                      lines=EXAMPLE_LINKS_LEN, 
                                                      info="Enter a list of URLs, one per line", 
                                                      show_label=False, 
                                                      interactive=True)
                            
                                with gr.Row():
                                    url_docs_upload = gr.Button(value="Add to Context")
                                    url_docs_clear = gr.Button(value="Clear Context")

                            with gr.TabItem("Files", id=1) as pdf_tab:
                                docs_upload = gr.File(interactive=True, 
                                                          show_label=False, 
                                                          file_types=[".pdf", ".txt", ".csv", ".md", ".docx", ".doc", ".pptx", ".xlsx", ".html", ".htm", ".eml"], 
                                                          file_count="multiple")
                                docs_clear = gr.Button(value="Clear Context")
                                context_files_display = gr.Markdown(
                                    value="_No documents in context._",
                                    elem_id="context-files-panel",
                                )
    
                    # Fourth tab item is for the actions output console. 
                    with gr.TabItem("Monitor", id=3) as console_settings:
                        gr.Markdown(
                            """
                            ##### Use the Monitor tab to see the agent in action
                            - Actions Console: View the actions taken by the agent
                            - Response Trace: Full analysis behind the latest response
                            """
                            )
                        gr.HTML('<hr style="border:1px solid #ccc; margin: 10px 0;">')
                        with gr.Tabs(selected=0) as console_tabs:
                            with gr.TabItem("Actions Console", id=0) as actions_tab:
                                logs = gr.Textbox(show_label=False, lines=18, max_lines=18, interactive=False)
                            with gr.TabItem("Response Trace", id=1) as trace_tab:
                                actions = gr.JSON(
                                    scale=1,
                                    show_label=False,
                                    visible=True,
                                    elem_id="contextbox",
                                )
                    
                    # Fifth tab item is for collapsing the entire settings pane for readability. 
                    with gr.TabItem("Hide All Settings", id=4) as hide_all_settings:
                        gr.Markdown("")

        page.load(logger.read_logs, None, logs, every=1)

        """ These helper functions hide all other quickstart steps when one step is expanded. """

        def _toggle_quickstart_steps(step):
            steps = ["Step 1: Submit a sample query",
                     "Step 2: Upload the sample dataset",
                     "Step 3: Resubmit the sample query",
                     "Step 4: Monitor the results",
                     "Step 5: Next steps"]
            visible = [False, False, False, False, False]
            visible[steps.index(step)] = True
            return {
                step_1: gr.update(visible=visible[0]),
                step_2: gr.update(visible=visible[1]),
                step_3: gr.update(visible=visible[2]),
                step_4: gr.update(visible=visible[3]),
                step_5: gr.update(visible=visible[4]),
            }

        step_1_btn.click(_toggle_quickstart_steps, [step_1_btn], [step_1, step_2, step_3, step_4, step_5])
        step_2_btn.click(_toggle_quickstart_steps, [step_2_btn], [step_1, step_2, step_3, step_4, step_5])
        step_3_btn.click(_toggle_quickstart_steps, [step_3_btn], [step_1, step_2, step_3, step_4, step_5])
        step_4_btn.click(_toggle_quickstart_steps, [step_4_btn], [step_1, step_2, step_3, step_4, step_5])
        step_5_btn.click(_toggle_quickstart_steps, [step_5_btn], [step_1, step_2, step_3, step_4, step_5])

        """ These helper functions hide all settings when collapsed, and displays all settings when expanded. """

        def _toggle_hide_all_settings():
            return {
                settings_column: gr.update(visible=False),
                hidden_settings_column: gr.update(visible=True),
            }

        def _toggle_show_all_settings():
            return {
                settings_column: gr.update(visible=True),
                settings_tabs: gr.update(selected=0),
                hidden_settings_column: gr.update(visible=False),
            }

        hide_all_settings.select(_toggle_hide_all_settings, None, [settings_column, hidden_settings_column])
        show_settings.click(_toggle_show_all_settings, None, [settings_column, settings_tabs, hidden_settings_column])

        """ These helper functions hide the expanded component model settings when the Hide tab is clicked. """
        
        def _toggle_hide_router():
            return {
                group_router: gr.update(visible=False),
                router_tabs: gr.update(selected=0),
                router_btn: gr.update(visible=True),
            }

        def _toggle_hide_retrieval():
            return {
                group_retrieval: gr.update(visible=False),
                retrieval_tabs: gr.update(selected=0),
                retrieval_btn: gr.update(visible=True),
            }

        def _toggle_hide_generator():
            return {
                group_generator: gr.update(visible=False),
                generator_tabs: gr.update(selected=0),
                generator_btn: gr.update(visible=True),
            }

        def _toggle_hide_hallucination():
            return {
                group_hallucination: gr.update(visible=False),
                hallucination_tabs: gr.update(selected=0),
                hallucination_btn: gr.update(visible=True),
            }

        def _toggle_hide_answer():
            return {
                group_answer: gr.update(visible=False),
                answer_tabs: gr.update(selected=0),
                answer_btn: gr.update(visible=True),
            }

        router_hide.select(_toggle_hide_router, None, [group_router, router_tabs, router_btn])
        retrieval_hide.select(_toggle_hide_retrieval, None, [group_retrieval, retrieval_tabs, retrieval_btn])
        generator_hide.select(_toggle_hide_generator, None, [group_generator, generator_tabs, generator_btn])
        hallucination_hide.select(_toggle_hide_hallucination, None, [group_hallucination, hallucination_tabs, hallucination_btn])
        answer_hide.select(_toggle_hide_answer, None, [group_answer, answer_tabs, answer_btn])

        """ These helper functions set state and prompts when either the NIM or API Endpoint tabs are selected. """
        
        def _update_gpu_counts(component: str, gpu_type: str):
            """Update the available GPU counts for selected GPU type."""
            counts = gpu_compatibility.get_supported_gpu_counts(gpu_type)
            components = {
                "router": [nim_router_gpu_count, nim_router_id, nim_router_warning],
                "retrieval": [nim_retrieval_gpu_count, nim_retrieval_id, nim_retrieval_warning],
                "generator": [nim_generator_gpu_count, nim_generator_id, nim_generator_warning],
                "hallucination": [nim_hallucination_gpu_count, nim_hallucination_id, nim_hallucination_warning],
                "answer": [nim_answer_gpu_count, nim_answer_id, nim_answer_warning]
            }
            return {
                components[component][0]: gr.update(choices=counts, value=None, interactive=True),
                components[component][1]: gr.update(choices=[], value=None, interactive=False),
                components[component][2]: gr.update(visible=False, value="")
            }
        
        def _update_compatible_models(component: str, gpu_type: str, num_gpus: str):
            """Update the compatible models list based on GPU configuration."""
            if not gpu_type or not num_gpus:
                components = {
                    "router": [nim_router_id, nim_router_warning],
                    "retrieval": [nim_retrieval_id, nim_retrieval_warning],
                    "generator": [nim_generator_id, nim_generator_warning],
                    "hallucination": [nim_hallucination_id, nim_hallucination_warning],
                    "answer": [nim_answer_id, nim_answer_warning]
                }
                return {
                    components[component][0]: gr.update(choices=[], value=None, interactive=False),
                    components[component][1]: gr.update(visible=False, value="")
                }
            
            compatibility = gpu_compatibility.get_compatible_models(gpu_type, num_gpus)
            
            if compatibility["warning_message"]:
                components = {
                    "router": [nim_router_id, nim_router_warning],
                    "retrieval": [nim_retrieval_id, nim_retrieval_warning],
                    "generator": [nim_generator_id, nim_generator_warning],
                    "hallucination": [nim_hallucination_id, nim_hallucination_warning],
                    "answer": [nim_answer_id, nim_answer_warning]
                }
                return {
                    components[component][0]: gr.update(choices=[], value=None, interactive=False),
                    components[component][1]: gr.update(visible=True, value=f"⚠️ {compatibility['warning_message']}")
                }
            
            components = {
                "router": [nim_router_id, nim_router_warning],
                "retrieval": [nim_retrieval_id, nim_retrieval_warning],
                "generator": [nim_generator_id, nim_generator_warning],
                "hallucination": [nim_hallucination_id, nim_hallucination_warning],
                "answer": [nim_answer_id, nim_answer_warning]
            }
            return {
                components[component][0]: gr.update(
                    choices=compatibility["compatible_models"],
                    value=compatibility["compatible_models"][0] if compatibility["compatible_models"] else None,
                    interactive=True
                ),
                components[component][1]: gr.update(visible=False, value="")
            }

        # Add the event handlers for all components
        # nim_router_gpu_type.change(lambda x: _update_gpu_counts("router", x), nim_router_gpu_type, 
        #                          [nim_router_gpu_count, nim_router_id, nim_router_warning])
        # nim_router_gpu_count.change(lambda x, y: _update_compatible_models("router", x, y), 
        #                           [nim_router_gpu_type, nim_router_gpu_count], 
        #                           [nim_router_id, nim_router_warning])

        # nim_retrieval_gpu_type.change(lambda x: _update_gpu_counts("retrieval", x), nim_retrieval_gpu_type, 
        #                             [nim_retrieval_gpu_count, nim_retrieval_id, nim_retrieval_warning])
        # nim_retrieval_gpu_count.change(lambda x, y: _update_compatible_models("retrieval", x, y), 
        #                              [nim_retrieval_gpu_type, nim_retrieval_gpu_count], 
        #                              [nim_retrieval_id, nim_retrieval_warning])

        # nim_generator_gpu_type.change(lambda x: _update_gpu_counts("generator", x), nim_generator_gpu_type, 
        #                             [nim_generator_gpu_count, nim_generator_id, nim_generator_warning])
        # nim_generator_gpu_count.change(lambda x, y: _update_compatible_models("generator", x, y), 
        #                              [nim_generator_gpu_type, nim_generator_gpu_count], 
        #                              [nim_generator_id, nim_generator_warning])

        # nim_hallucination_gpu_type.change(lambda x: _update_gpu_counts("hallucination", x), nim_hallucination_gpu_type, 
        #                                 [nim_hallucination_gpu_count, nim_hallucination_id, nim_hallucination_warning])
        # nim_hallucination_gpu_count.change(lambda x, y: _update_compatible_models("hallucination", x, y), 
        #                                  [nim_hallucination_gpu_type, nim_hallucination_gpu_count], 
        #                                  [nim_hallucination_id, nim_hallucination_warning])

        # nim_answer_gpu_type.change(lambda x: _update_gpu_counts("answer", x), nim_answer_gpu_type, 
        #                          [nim_answer_gpu_count, nim_answer_id, nim_answer_warning])
        # nim_answer_gpu_count.change(lambda x, y: _update_compatible_models("answer", x, y), 
        #                           [nim_answer_gpu_type, nim_answer_gpu_count], 
        #                           [nim_answer_id, nim_answer_warning])

        """ These helper functions track the API Endpoint selected and regenerate the prompt accordingly.
        All Nemotron 3 models (Nano, Super, Ultra) share the same prompt structure, so switching models
        resets the prompt to the same shared default. """

        def _toggle_model_router(selected_model: str):
            return gr.update(value=prompts_nemotron.router_prompt)
        
        def _toggle_model_retrieval(selected_model: str):
            return gr.update(value=prompts_nemotron.retrieval_prompt)

        def _toggle_model_generator(selected_model: str):
            return gr.update(value=prompts_nemotron.generator_prompt)
            
        def _toggle_model_hallucination(selected_model: str):
            return gr.update(value=prompts_nemotron.hallucination_prompt)
            
        def _toggle_model_answer(selected_model: str):
            return gr.update(value=prompts_nemotron.answer_prompt)

        # Update default prompts when an API endpoint model is selected from the dropdown
        # (This applies only to the "API Endpoints" tab — not to self-hosted NIM configurations)

        model_router.change(_toggle_model_router, [model_router], [prompt_router])
        model_retrieval.change(_toggle_model_retrieval, [model_retrieval], [prompt_retrieval])
        model_generator.change(_toggle_model_generator, [model_generator], [prompt_generator])
        model_hallucination.change(_toggle_model_hallucination, [model_hallucination], [prompt_hallucination])
        model_answer.change(_toggle_model_answer, [model_answer], [prompt_answer])

        # Toggle between NIM and API mode by setting `*_use_nim` state based on selected tab
        # - Selecting "API Endpoints" sets use_nim = False (use hosted model)
        # - Selecting "Self-Hosted Endpoint" sets use_nim = True (use local NIM container)
        
        # router eventhandlers
        router_api.select(lambda: (False,), [], [router_use_nim])
        router_nim.select(lambda: (True,), [], [router_use_nim])

        router_api.select(lambda: "💻 **Using API Endpoint**", [], [router_mode_banner])
        router_nim.select(lambda: "🛠️ **Using Self-Hosted Endpoint**", [], [router_mode_banner])

        # retrieval eventhandlers   
        retrieval_api.select(lambda: (False,), [], [retrieval_use_nim])
        retrieval_nim.select(lambda: (True,), [], [retrieval_use_nim])

        retrieval_api.select(lambda: "💻 **Using API Endpoint**", [], [retrieval_mode_banner])
        retrieval_nim.select(lambda: "🛠️ **Using Self-Hosted Endpoint**", [], [retrieval_mode_banner])

        # generator eventhandlers
        generator_api.select(lambda: (False,), [], [generator_use_nim])
        generator_nim.select(lambda: (True,), [], [generator_use_nim])

        generator_api.select(lambda: "💻 **Using API Endpoint**", [], [generator_mode_banner])
        generator_nim.select(lambda: "🛠️ **Using Self-Hosted Endpoint**", [], [generator_mode_banner])

        # hallucination eventhandlers
        hallucination_api.select(lambda: (False,), [], [hallucination_use_nim])
        hallucination_nim.select(lambda: (True,), [], [hallucination_use_nim])

        hallucination_api.select(lambda: "💻 **Using API Endpoint**", [], [hallucination_mode_banner])
        hallucination_nim.select(lambda: "🛠️ **Using Self-Hosted Endpoint**", [], [hallucination_mode_banner])

        # answer eventhandlers
        answer_api.select(lambda: (False,), [], [answer_use_nim])
        answer_nim.select(lambda: (True,), [], [answer_use_nim])

        answer_api.select(lambda: "💻 **Using API Endpoint**", [], [answer_mode_banner])
        answer_nim.select(lambda: "🛠️ **Using Self-Hosted Endpoint**", [], [answer_mode_banner])
        
        """ These helper functions upload and clear the documents and webpages to/from the ChromaDB. """

        def _list_context_files():
            """Read Chroma and return a markdown summary of loaded files."""
            import os
            from collections import Counter
            try:
                vs = database.Chroma(
                    collection_name="rag-chroma",
                    embedding_function=database.OllamaEmbeddings(),
                    persist_directory="/project/data",
                )
                data = vs.get()
                if not data["ids"]:
                    return "_No documents in context._"
                sources = Counter(m.get("source", "?") for m in data["metadatas"])
                out = [f"**Documents in context ({len(sources)}):**", ""]
                for src, count in sources.most_common():
                    name = os.path.basename(src) if src != "?" else "unknown"
                    suffix = "chunk" if count == 1 else "chunks"
                    out.append(f"- `{name}` — {count} {suffix}")
                return chr(10).join(out)
            except Exception as e:
                return f"_Could not read context: {e}_"


        def _upload_documents_files(files, progress=gr.Progress()):
            progress(0.25, desc="Initializing Task")
            time.sleep(0.75)
            progress(0.5, desc="Uploading Docs")
            
            import shutil
            import os
            
            # Engineering Standard: Copy uploads to a deterministic landing zone
            os.makedirs("/project/uploads", exist_ok=True)
            for old_file in os.listdir("/project/uploads"):
                os.remove(os.path.join("/project/uploads", old_file))
                
            for f in files:
                src_path = getattr(f, 'path', getattr(f, 'name', str(f)))
                if os.path.exists(src_path):
                    filename = os.path.basename(src_path)
                    dest_path = os.path.join("/project/uploads", filename)
                    shutil.copy(src_path, dest_path)
                    print(f"[Documents] Copied {filename} to /project/uploads/")

            # Only ingest non-prompt files into Chroma
            files_to_ingest = []
            for f in files:
                name = f.get('orig_name', '').lower() if isinstance(f, dict) else str(f).lower()
                if not name.endswith(('.md', '.txt')):
                    files_to_ingest.append(f)
            
            if files_to_ingest:
                database.upload_files(files_to_ingest)
                for _name, _reason in database.LOAD_FAILURES:
                    gr.Warning(f"Could not read {_name}: {_reason}. It was NOT added to the context.")
            progress(0.75, desc="Cleaning Up")
            time.sleep(0.75)
            return {
                url_docs_clear: gr.update(value="Clear Docs", variant="secondary", interactive=True),
                docs_clear: gr.update(value="Clear Docs", variant="secondary", interactive=True),
                agentic_flow: gr.update(visible=True),
                context_files_display: gr.update(value=_list_context_files()),
                docs_upload: gr.update(value=None),
            }

        def _upload_documents(docs: str, progress=gr.Progress()):
            progress(0.2, desc="Initializing Task")
            time.sleep(0.75)
            progress(0.4, desc="Processing URL List")
            docs_list = docs.splitlines()
            progress(0.6, desc="Creating Context")
            vectorstore = database.upload(docs_list)
            progress(0.8, desc="Cleaning Up")
            time.sleep(0.75)
            if vectorstore is None:
                return {
                    url_docs_upload: gr.update(value="No valid URLS - Try again", variant="secondary", interactive=True),
                    url_docs_clear: gr.update(value="Clear Context", variant="secondary", interactive=False),
                    docs_clear: gr.update(value="Clear Context", variant="secondary", interactive=False),
                    agentic_flow: gr.update(visible=False),  # or leave as-is if flow is independent
                }
            return {
                url_docs_upload: gr.update(value="Context Created", variant="primary", interactive=False),
                url_docs_clear: gr.update(value="Clear Context", variant="secondary", interactive=True),
                docs_clear: gr.update(value="Clear Context", variant="secondary", interactive=True),
                agentic_flow: gr.update(visible=True),
            }

        def _clear_documents(progress=gr.Progress()):
            progress(0.25, desc="Initializing Task")
            time.sleep(0.75)
            progress(0.5, desc="Clearing Context")
            global _UPLOADED_FILES
            _UPLOADED_FILES = []
            database._clear()
            progress(0.75, desc="Cleaning Up")
            time.sleep(0.75)
            return {
                url_docs_upload: gr.update(value="Add to Context", variant="secondary", interactive=True),
                url_docs_clear: gr.update(value="Context Cleared", variant="primary", interactive=False),
                docs_upload: gr.update(value=None),
                docs_clear: gr.update(value="Context Cleared", variant="primary", interactive=False),
                agentic_flow: gr.update(visible=True),
                context_files_display: gr.update(value="_No documents in context._"),
            }

        url_docs_upload.click(_upload_documents, [url_docs], [url_docs_upload, url_docs_clear, docs_clear, agentic_flow])
        url_docs_clear.click(_clear_documents, [], [url_docs_upload, url_docs_clear, docs_upload, docs_clear, agentic_flow, context_files_display])
        docs_upload.upload(_upload_documents_files, [docs_upload], [url_docs_clear, docs_clear, agentic_flow, context_files_display, docs_upload])
        docs_clear.click(_clear_documents, [], [url_docs_upload, url_docs_clear, docs_upload, docs_clear, agentic_flow, context_files_display])

        """ These helper functions set state and prompts when either the NIM or API Endpoint tabs are selected. """
        
        def _toggle_model_tab():
            return {
                group_router: gr.update(visible=False),
                group_retrieval: gr.update(visible=False),
                group_generator: gr.update(visible=False),
                group_hallucination: gr.update(visible=False),
                group_answer: gr.update(visible=False),
                router_btn: gr.update(visible=True),
                retrieval_btn: gr.update(visible=True),
                generator_btn: gr.update(visible=True),
                hallucination_btn: gr.update(visible=True),
                answer_btn: gr.update(visible=True),
            }
        
        agent_settings.select(_toggle_model_tab, [], [group_router,
                                                      group_retrieval,
                                                      group_generator,
                                                      group_hallucination,
                                                      group_answer,
                                                      router_btn,
                                                      retrieval_btn,
                                                      generator_btn,
                                                      hallucination_btn,
                                                      answer_btn])

        """ This helper function ensures only one component model settings are expanded at a time when selected. """

        def _toggle_model(btn: str):
            if btn == "Router":
                group_visible = [True, False, False, False, False]
                button_visible = [False, True, True, True, True]
            elif btn == "Retrieval Grader":
                group_visible = [False, True, False, False, False]
                button_visible = [True, False, True, True, True]
            elif btn == "Generator":
                group_visible = [False, False, True, False, False]
                button_visible = [True, True, False, True, True]
            elif btn == "Hallucination Grader":
                group_visible = [False, False, False, True, False]
                button_visible = [True, True, True, False, True]
            elif btn == "Answer Grader":
                group_visible = [False, False, False, False, True]
                button_visible = [True, True, True, True, False]
            return {
                group_router: gr.update(visible=group_visible[0]),
                group_retrieval: gr.update(visible=group_visible[1]),
                group_generator: gr.update(visible=group_visible[2]),
                group_hallucination: gr.update(visible=group_visible[3]),
                group_answer: gr.update(visible=group_visible[4]),
                router_btn: gr.update(visible=button_visible[0]),
                retrieval_btn: gr.update(visible=button_visible[1]),
                generator_btn: gr.update(visible=button_visible[2]),
                hallucination_btn: gr.update(visible=button_visible[3]),
                answer_btn: gr.update(visible=button_visible[4]),
            }

        router_btn.click(_toggle_model, [router_btn], [group_router,
                                                       group_retrieval,
                                                       group_generator,
                                                       group_hallucination,
                                                       group_answer,
                                                       router_btn,
                                                       retrieval_btn,
                                                       generator_btn,
                                                       hallucination_btn,
                                                       answer_btn])
        
        retrieval_btn.click(_toggle_model, [retrieval_btn], [group_router,
                                                                           group_retrieval,
                                                                           group_generator,
                                                                           group_hallucination,
                                                                           group_answer,
                                                                           router_btn,
                                                                           retrieval_btn,
                                                                           generator_btn,
                                                                           hallucination_btn,
                                                                           answer_btn])
        
        generator_btn.click(_toggle_model, [generator_btn], [group_router,
                                                             group_retrieval,
                                                             group_generator,
                                                             group_hallucination,
                                                             group_answer,
                                                             router_btn,
                                                             retrieval_btn,
                                                             generator_btn,
                                                             hallucination_btn,
                                                             answer_btn])
        
        hallucination_btn.click(_toggle_model, [hallucination_btn], [group_router,
                                                                                   group_retrieval,
                                                                                   group_generator,
                                                                                   group_hallucination,
                                                                                   group_answer,
                                                                                   router_btn,
                                                                                   retrieval_btn,
                                                                                   generator_btn,
                                                                                   hallucination_btn,
                                                                                   answer_btn])
        
        answer_btn.click(_toggle_model, [answer_btn], [group_router,
                                                                     group_retrieval,
                                                                     group_generator,
                                                                     group_hallucination,
                                                                     group_answer,
                                                                     router_btn,
                                                                     retrieval_btn,
                                                                     generator_btn,
                                                                     hallucination_btn,
                                                                     answer_btn])

        """ This helper function builds out the submission function call when a user submits a query. """
        
# V2.0: Multimodal router - images to VLM, text to RAG pipeline
        def _multimodal_router(multimodal_value, *rag_args):
            """Route text to RAG, images to VLM, audio to local Whisper."""
            if isinstance(multimodal_value, dict):
                text = (multimodal_value.get("text") or "").strip()
                files = multimodal_value.get("files") or []
            else:
                text = str(multimodal_value or "").strip()
                files = []
        
            IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
            AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".aac", ".opus")
            DOC_EXTS   = (".pdf", ".txt", ".csv", ".md", ".docx", ".doc",
                          ".pptx", ".xlsx", ".html", ".htm", ".eml")
        
            image_paths = []
            audio_paths = []
            doc_paths   = []
            for f in files:
                if isinstance(f, dict):
                    p = f.get("path") or ""
                    n = (f.get("orig_name") or f.get("name") or "").lower()
                elif isinstance(f, str):
                    p = f
                    n = f.lower()
                else:
                    continue
                if n.endswith(IMAGE_EXTS):
                    image_paths.append(p)
                elif n.endswith(AUDIO_EXTS):
                    audio_paths.append(p)
                elif n.endswith(DOC_EXTS):
                    doc_paths.append(p)
        
            # ---------- Document Prompt Path (.md / .txt) ----------
            DOC_EXTS = (".md", ".txt")
            doc_prompts = []
            for f in files:
                if isinstance(f, dict):
                    p = f.get("path") or ""
                    n = (f.get("orig_name") or f.get("name") or "").lower()
                elif isinstance(f, str):
                    p = f
                    n = f.lower()
                else:
                    continue
                
                if n.endswith(DOC_EXTS):
                    try:
                        with open(p, 'r', encoding='utf-8') as doc_file:
                            doc_prompts.append(doc_file.read())
                    except Exception as e:
                        print(f"[Prompt] Failed to read {n}: {e}")

            # If we found .md/.txt files, append their text to the user's message
            if doc_prompts:
                text += "\n\n=== STRICT INSTRUCTIONS ===\n" + "\n".join(doc_prompts)
                print(f"[Prompt] Attached {len(doc_prompts)} instruction file(s) directly to the prompt.")

            # ---------- Image path ----------
            if image_paths:
                question = text or "Describe this image in detail."
                chat_history = rag_args[-1] if rag_args else []
        
                print("")
                print("[VLM] --------------------------------------------")
                print("[VLM] Analyzing image: " + image_paths[0])
                print("[VLM] Question: " + question)
        
                yield gr.update(value={"text": "", "files": []}), chat_history + [[text or "[Image uploaded]", "Analyzing image..."]], gr.update(show_label=False), gr.update(value=None)
        
                result = _analyze_image_with_vlm(image_paths[0], question)
                print("[VLM] Analysis delivered")
        
                yield gr.update(value={"text": "", "files": []}), chat_history + [[text or "[Image uploaded]", result]], gr.update(show_label=False), gr.update(value=None)
        
            # ---------- Audio path ----------
            elif audio_paths:
                prompt = text or "Transcribe and analyze this audio."
                chat_history = rag_args[-1] if rag_args else []
        
                print("")
                print("[Whisper] --------------------------------------------")
                print("[Whisper] Transcribing: " + audio_paths[0])
        
                yield gr.update(value={"text": "", "files": []}), chat_history + [[text or "[Audio uploaded]", "Transcribing audio locally..."]], gr.update(show_label=False), gr.update(value=None)
        
                transcript = _transcribe_audio_with_whisper(audio_paths[0])
                print("[Whisper] Transcript: " + transcript[:120] + ("..." if len(transcript) > 120 else ""))
        
                # Now feed the transcribed text through the RAG pipeline
                augmented_prompt = f"{prompt}\n\nAudio transcript:\n{transcript}"
                yield from _my_build_stream(augmented_prompt, *rag_args)
        
            # ---------- Document path ----------
            elif doc_paths:
                chat_history = rag_args[-1] if rag_args else []

                print("")
                print("[Documents] --------------------------------------------")
                print(f"[Documents] Ingesting {len(doc_paths)} file(s) from chat + button")
                for p in doc_paths:
                    print(f"[Documents]   - {p}")

                yield (gr.update(value={"text": "", "files": []}),
                       chat_history + [[text or "[Document uploaded]", "Ingesting document(s) into context..."]],
                       gr.update(show_label=False), gr.update(value=None))

                database.upload_files(doc_paths)

                if database.LOAD_FAILURES:
                    _lines = "\n".join(f"- {n}: {r}" for n, r in database.LOAD_FAILURES)
                    _ok = len(doc_paths) - len(database.LOAD_FAILURES)
                    _msg = ("**Some files could not be read and were NOT added to the context:**\n" + _lines +
                            ("\n\nContinuing with the files that did load." if _ok > 0
                             else "\n\nNo file could be read, so I have stopped here."))
                    yield (gr.update(value={"text": "", "files": []}),
                           chat_history + [[text or "[Document uploaded]", _msg]],
                           gr.update(show_label=False), gr.update(value=None))
                    if _ok <= 0:
                        return
                    if rag_args:   # keep the warning in the chat history above the coming answer
                        rag_args = tuple(rag_args[:-1]) + (chat_history + [[text or "[Document uploaded]", _msg]],)

                question = text or "Summarize the uploaded document."
                yield from _my_build_stream(question, *rag_args)

            # ---------- Text-only path ----------
            else:
                yield from _my_build_stream(text, *rag_args)
        
        
        
        _my_build_stream = functools.partial(_stream_predict, client, app)

        # Submit a sample query
        sample_query_1.click(
            _my_build_stream, [sample_query_1, 
                               model_generator,
                               model_router,
                               model_retrieval,
                               model_hallucination,
                               model_answer,
                               prompt_generator,
                               prompt_router,
                               prompt_retrieval,
                               prompt_hallucination,
                               prompt_answer,
                               router_use_nim,
                               retrieval_use_nim,
                               generator_use_nim,
                               hallucination_use_nim,
                               answer_use_nim,
                               nim_generator_ip,
                               nim_router_ip,
                               nim_retrieval_ip,
                               nim_hallucination_ip,
                               nim_answer_ip,
                               nim_generator_port,
                               nim_router_port,
                               nim_retrieval_port,
                               nim_hallucination_port,
                               nim_answer_port,
                               nim_generator_id,
                               nim_router_id,
                               nim_retrieval_id,
                               nim_hallucination_id,
                               nim_answer_id,
                               chatbot], [msg, chatbot, actions, download_file]
        )

        sample_query_2.click(
            _my_build_stream, [sample_query_2, 
                               model_generator,
                               model_router,
                               model_retrieval,
                               model_hallucination,
                               model_answer,
                               prompt_generator,
                               prompt_router,
                               prompt_retrieval,
                               prompt_hallucination,
                               prompt_answer,
                               router_use_nim,
                               retrieval_use_nim,
                               generator_use_nim,
                               hallucination_use_nim,
                               answer_use_nim,
                               nim_generator_ip,
                               nim_router_ip,
                               nim_retrieval_ip,
                               nim_hallucination_ip,
                               nim_answer_ip,
                               nim_generator_port,
                               nim_router_port,
                               nim_retrieval_port,
                               nim_hallucination_port,
                               nim_answer_port,
                               nim_generator_id,
                               nim_router_id,
                               nim_retrieval_id,
                               nim_hallucination_id,
                               nim_answer_id,
                               chatbot], [msg, chatbot, actions, download_file]
        )

        sample_query_3.click(
            _my_build_stream, [sample_query_3, 
                               model_generator,
                               model_router,
                               model_retrieval,
                               model_hallucination,
                               model_answer,
                               prompt_generator,
                               prompt_router,
                               prompt_retrieval,
                               prompt_hallucination,
                               prompt_answer,
                               router_use_nim,
                               retrieval_use_nim,
                               generator_use_nim,
                               hallucination_use_nim,
                               answer_use_nim,
                               nim_generator_ip,
                               nim_router_ip,
                               nim_retrieval_ip,
                               nim_hallucination_ip,
                               nim_answer_ip,
                               nim_generator_port,
                               nim_router_port,
                               nim_retrieval_port,
                               nim_hallucination_port,
                               nim_answer_port,
                               nim_generator_id,
                               nim_router_id,
                               nim_retrieval_id,
                               nim_hallucination_id,
                               nim_answer_id,
                               chatbot], [msg, chatbot, actions, download_file]
        )

        sample_query_4.click(
            _my_build_stream, [sample_query_4, 
                               model_generator,
                               model_router,
                               model_retrieval,
                               model_hallucination,
                               model_answer,
                               prompt_generator,
                               prompt_router,
                               prompt_retrieval,
                               prompt_hallucination,
                               prompt_answer,
                               router_use_nim,
                               retrieval_use_nim,
                               generator_use_nim,
                               hallucination_use_nim,
                               answer_use_nim,
                               nim_generator_ip,
                               nim_router_ip,
                               nim_retrieval_ip,
                               nim_hallucination_ip,
                               nim_answer_ip,
                               nim_generator_port,
                               nim_router_port,
                               nim_retrieval_port,
                               nim_hallucination_port,
                               nim_answer_port,
                               nim_generator_id,
                               nim_router_id,
                               nim_retrieval_id,
                               nim_hallucination_id,
                               nim_answer_id,
                               chatbot], [msg, chatbot, actions, download_file]
        )
        
        msg.submit(
            _multimodal_router, [msg, 
                               model_generator,
                               model_router,
                               model_retrieval,
                               model_hallucination,
                               model_answer,
                               prompt_generator,
                               prompt_router,
                               prompt_retrieval,
                               prompt_hallucination,
                               prompt_answer,
                               router_use_nim,
                               retrieval_use_nim,
                               generator_use_nim,
                               hallucination_use_nim,
                               answer_use_nim,
                               nim_generator_ip,
                               nim_router_ip,
                               nim_retrieval_ip,
                               nim_hallucination_ip,
                               nim_answer_ip,
                               nim_generator_port,
                               nim_router_port,
                               nim_retrieval_port,
                               nim_hallucination_port,
                               nim_answer_port,
                               nim_generator_id,
                               nim_router_id,
                               nim_retrieval_id,
                               nim_hallucination_id,
                               nim_answer_id,
                               chatbot], [msg, chatbot, actions, download_file]
        )

        # V1.7: Mode selector change handler
        def _switch_mode(selected_mode: str):
            is_remote = "Remote" in selected_mode
            remote_model = "nvidia/nemotron-3-super-120b-a12b"
            local_router = "llama3:latest"
            local_generator = "phi4:14b"
            if is_remote:
                return (
                    False, False, False, False, False,
                    gr.update(value=remote_model),
                    gr.update(value=remote_model),
                    gr.update(value=remote_model),
                    gr.update(value=remote_model),
                    gr.update(value=remote_model),
                    gr.update(value=local_router),
                    gr.update(value=local_router),
                    gr.update(value=local_generator),
                    gr.update(value=local_router),
                    gr.update(value=local_router),
                    gr.update(selected=0),
                    gr.update(selected=0),
                    gr.update(selected=0),
                    gr.update(selected=0),
                    gr.update(selected=0),
                    gr.update(value="🌐 **Current Mode: Remote (NGC)**"),
                )
            else:
                return (
                    True, True, True, True, True,
                    gr.update(value=remote_model),
                    gr.update(value=remote_model),
                    gr.update(value=remote_model),
                    gr.update(value=remote_model),
                    gr.update(value=remote_model),
                    gr.update(value=local_router),
                    gr.update(value=local_router),
                    gr.update(value=local_generator),
                    gr.update(value=local_router),
                    gr.update(value=local_router),
                    gr.update(selected=1),
                    gr.update(selected=1),
                    gr.update(selected=1),
                    gr.update(selected=1),
                    gr.update(selected=1),
                    gr.update(value="💻 **Current Mode: Local (Ollama)**"),
                )

        mode_selector.change(
            _switch_mode,
            inputs=[mode_selector],
            outputs=[
                router_use_nim, retrieval_use_nim, generator_use_nim, hallucination_use_nim, answer_use_nim,
                model_router, model_retrieval, model_generator, model_hallucination, model_answer,
                nim_router_id, nim_retrieval_id, nim_generator_id, nim_hallucination_id, nim_answer_id,
                router_tabs, retrieval_tabs, generator_tabs, hallucination_tabs, answer_tabs,
                mode_banner,
            ],
        )

    page.queue()
    return page

""" This helper function verifies that a user query is nonempty. """

def valid_input(query: str):
    return False if query.isspace() or query is None or query == "" or query == '' else True


""" This helper function provides error outputs for the query. """
def _get_query_error_message(e: Exception) -> str:
    if isinstance(e, GraphRecursionError):
        err = QUERY_ERROR_MESSAGES["GraphRecursionError"]
    elif isinstance(e, HTTPError):
        if e.response is not None and e.response.status_code == 401:
            err = QUERY_ERROR_MESSAGES["AuthenticationError"]
        else:
            err = QUERY_ERROR_MESSAGES["HTTPError"]
    elif isinstance(e, TavilyAPIError):
        err = QUERY_ERROR_MESSAGES["TavilyAPIError"]
    else:
        err = QUERY_ERROR_MESSAGES["Unknown"]

    return f"{err['title']}\n\n{err['body']}"




""" This helper function executes and generates a response to the user query. """
def _stream_predict(
    client: chat_client.ChatClient,
    app, 
    question: str,
    model_generator: str,
    model_router: str,
    model_retrieval: str,
    model_hallucination: str,
    model_answer: str,
    prompt_generator: str,
    prompt_router: str,
    prompt_retrieval: str,
    prompt_hallucination: str,
    prompt_answer: str,
    router_use_nim: bool,
    retrieval_use_nim: bool,
    generator_use_nim: bool,
    hallucination_use_nim: bool,
    answer_use_nim: bool,
    nim_generator_ip: str,
    nim_router_ip: str,
    nim_retrieval_ip: str,
    nim_hallucination_ip: str,
    nim_answer_ip: str,
    nim_generator_port: str,
    nim_router_port: str,
    nim_retrieval_port: str,
    nim_hallucination_port: str,
    nim_answer_port: str,
    nim_generator_id: str,
    nim_router_id: str,
    nim_retrieval_id: str,
    nim_hallucination_id: str,
    nim_answer_id: str,
    chat_history: List[Tuple[str, str]],
) -> Any:

    global _UPLOADED_FILES
    inputs = {"question": question, "file_paths": _UPLOADED_FILES, 
              "generator_model_id": model_generator, 
              "router_model_id": model_router, 
              "retrieval_model_id": model_retrieval, 
              "hallucination_model_id": model_hallucination, 
              "answer_model_id": model_answer, 
              "prompt_generator": prompt_generator, 
              "prompt_router": prompt_router, 
              "prompt_retrieval": prompt_retrieval, 
              "prompt_hallucination": prompt_hallucination, 
              "prompt_answer": prompt_answer, 
              "router_use_nim": router_use_nim, 
              "retrieval_use_nim": retrieval_use_nim, 
              "generator_use_nim": generator_use_nim, 
              "hallucination_use_nim": hallucination_use_nim, 
              "nim_generator_ip": nim_generator_ip,
              "nim_router_ip": nim_router_ip,
              "nim_retrieval_ip": nim_retrieval_ip,
              "nim_hallucination_ip": nim_hallucination_ip,
              "nim_answer_ip": nim_answer_ip,
              "nim_generator_port": nim_generator_port,
              "nim_router_port": nim_router_port,
              "nim_retrieval_port": nim_retrieval_port,
              "nim_hallucination_port": nim_hallucination_port,
              "nim_answer_port": nim_answer_port,
              "nim_generator_id": nim_generator_id,
              "nim_router_id": nim_router_id,
              "nim_retrieval_id": nim_retrieval_id,
              "nim_hallucination_id": nim_hallucination_id,
              "nim_answer_id": nim_answer_id,
              "answer_use_nim": answer_use_nim}
    
    if not valid_input(question):
        yield gr.update(value={"text": "", "files": []}), chat_history + [[str(question), "*** ERR: Unable to process query. Query cannot be empty. ***"]], gr.update(show_label=False), gr.update(value=None)
    else:
        print("\n[Query] ────────────────────────────────────────────")
        print(f'[Query] Processing: "{question}"')
        try:
            actions = {}
            config = RunnableConfig(recursion_limit=RECURSION_LIMIT)

            # Show the question in the chat window immediately, before the first
            # graph node finishes (the first node can take minutes on a local model).
            yield gr.update(value={"text": "", "files": []}), chat_history + [[question, "⏳ Working on it..."]], gr.update(show_label=False), gr.update(value=None)

            # Map graph node names to user-facing progress messages
            stage_messages = {
                "retrieve": "🔍 Searching your documents...",
                "grade_documents": "✅ Checking document relevance...",
                "websearch": "🌐 Searching the web...",
                "duckdb_agent": "📊 Analysing your spreadsheets...",
                "chat": "💬 Answering...",
                "generate": "✍️ Generating answer...",
            }

            node_name = ""
            for output in app.stream(inputs, config=config):
                actions.update(output)
                node_name = next(iter(output.keys()), "")
                stage_msg = stage_messages.get(node_name, "Working on getting you the best answer...")
                yield gr.update(value={"text": "", "files": []}), chat_history + [[question, stage_msg]], gr.update(value=actions), gr.update(value=None)
                time.sleep(0.4)  # force Gradio to render each stage
                for key, value in output.items():
                    final_value = value
            print("[Query] ✓ Response delivered to the chat window")

            # Direct chat answers: no report, chart or PDF.
            if node_name == "chat":
                yield gr.update(value={"text": "", "files": []}), chat_history + [[question, final_value["generation"]]], gr.update(show_label=False), gr.update(value=None)
                return
            
            # Save the report to disk BEFORE yielding to the UI
            import datetime
            import os
            try:
                os.makedirs("/output_local", exist_ok=True)
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                report_path = f"/output_local/Consulting_Report_{timestamp}.md"
                with open(report_path, "w", encoding="utf-8") as rf:
                    rf.write(final_value["generation"])
                print(f"[Output] ✓ Report successfully saved to {report_path}")
                
                # --- PDF EXPORT ENGINE (Base64 Safe) ---
                try:
                    import markdown
                    from xhtml2pdf import pisa
                    import os
                    import base64
                    
                    pdf_filename = report_path.split("/")[-1].replace(".md", ".pdf")
                    pdf_path = f"/output_local/{pdf_filename}"
                    tmp_pdf = f"/tmp/{pdf_filename}"
                    
                    html_body = markdown.markdown(final_value["generation"])
                    html_wrapper = f"""
                    <html>
                    <head>
                    <style>
                        @page {{ margin: 2cm; }}
                        body {{ font-family: Helvetica, sans-serif; font-size: 11pt; line-height: 1.6; color: #333; }}
                        h1, h2, h3 {{ color: #1a365d; }}
                        table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
                        th, td {{ border: 1px solid #cbd5e1; padding: 8px; text-align: left; }}
                        th {{ background-color: #f1f5f9; }}
                        .chart-container {{ text-align: center; margin-top: 20px; page-break-inside: avoid; }}
                    </style>
                    </head>
                    <body>
                        {html_body}
                    """
                    
                    chart_path = None
                    for doc in final_value.get("documents", []):
                        if doc.metadata.get("chart_path"):
                            chart_path = doc.metadata["chart_path"]
                            break
                            
                    if chart_path and os.path.exists(chart_path):
                        try:
                            with open(chart_path, "rb") as img_file:
                                b64_str = base64.b64encode(img_file.read()).decode("utf-8")
                            html_wrapper += f'<div class="chart-container"><img src="data:image/png;base64,{b64_str}" style="width:100%; max-width:600px;"></div>'
                            print(f"[Output] ✓ Chart embedded in PDF as Base64")
                        except Exception as img_err:
                            print(f"[Output] ⚠ Could not embed chart: {img_err}")
                        
                    html_wrapper += "</body></html>"
                    
                    # Write to /tmp first, then copy to G: drive
                    with open(tmp_pdf, "wb") as pdf_file:
                        pisa_status = pisa.CreatePDF(html_wrapper, dest=pdf_file)
                        
                    if not pisa_status.err:
                        import shutil
                        shutil.copy(tmp_pdf, pdf_path)
                        print(f"[Output] ✓ PDF successfully saved to {pdf_path}")
                    else:
                        print(f"[Output] ⚠ PDF generation error: {pisa_status.err}")
                except Exception as pdf_err:
                    print(f"[Output] ⚠ PDF generation skipped: {pdf_err}")
                    
            except Exception as e:
                print(f"[Output] ✗ Failed to save report: {e}")
                report_path = None

            # Create a temporary copy for Gradio to serve safely
            import shutil
            safe_path = f"/tmp/gradio/{timestamp}_Report.md"
            os.makedirs("/tmp/gradio", exist_ok=True)
            shutil.copy(report_path, safe_path)
            
            yield gr.update(value={"text": "", "files": []}), chat_history + [[question, final_value["generation"]]], gr.update(show_label=False), gr.update(value=safe_path)

        except Exception as e:
            traceback.print_exc()

            message = _get_query_error_message(e)
            print(f"[Query] ✗ Query failed ({type(e).__name__}) — an explanation was posted to the chat window")

            yield gr.update(value={"text": "", "files": []}), chat_history + [[question, message]], gr.update(show_label=False), gr.update(value=None)


_support_matrix_cache = None

def load_gpu_support_matrix() -> Dict:
    global _support_matrix_cache
    if _support_matrix_cache is None:
        matrix_path = os.path.join(os.path.dirname(__file__), '..', '..', 'nim_gpu_support_matrix.json')
        with open(matrix_path, 'r') as f:
            _support_matrix_cache = json.load(f)
    return _support_matrix_cache