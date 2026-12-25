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

import html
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

import traceback

# UI names and labels
SELF_HOSTED_TAB_NAME = "Self-Hosted Endpoint"
HOST_NAME = "Local NIM or Remote IP/Hostname"
HOST_PORT = "Host Port"
HOST_MODEL = "Model Name"


# Set recursion limit 
DEFAULT_RECURSION_LIMIT = 10
RECURSION_LIMIT = int(os.getenv("RECURSION_LIMIT", DEFAULT_RECURSION_LIMIT))


# Local Ollama inference configuration.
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
# Hosted role models, chosen by test on 2026-12-13 (test_hosted_lineup.py). NVIDIA retires models; a 410 error means
# pick another. step-5-preview was dropped: it failed 2 of 3 long answers.
NANO = "nvidia/nemotron-3.5-lightning-30b-a3b"      # retrieval grader: fast
SUPER = "nvidia/nemotron-3.5-super-vl-120b-a12b"    # router, generator
ULTRA = "nvidia/nemotron-3-ultra-550b-a55b"         # both answer graders: not the model that wrote
ROUTER_MODEL, GENERATOR_MODEL, GRADER_MODEL = SUPER, SUPER, ULTRA

# check if the internal API is set
INTERNAL_API = os.getenv('INTERNAL_API', 'no')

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
from chatui.utils import database, filetypes, governed, hosted, logger, readers, gpu_compatibility


PATH = "/"
TITLE = "Business Copilot"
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
    """Starting names for the hosted dropdowns; the live list is fetched only when the user picks hosted mode."""
    return [NANO, SUPER, ULTRA]

# V1.7: Detect reasoning models that break JSON parsers
REASONING_KEYWORDS = ["reasoning", "omni", "deepseek-r1", "-think"]

def is_reasoning_model(model_name: str) -> bool:
    """Detect models that may return content=null with reasoning_content,
    which breaks the JSON parsers used by Router and Graders."""
    name = model_name.lower()
    return any(kw in name for kw in REASONING_KEYWORDS)

# V2.1: Local audio transcription via faster-whisper
_WHISPER_MODEL_CACHE = {}
WHISPER_DIR = "/project/data/whisper-small"

def _get_whisper_model():
    """Load (and cache) the speech model from disk. CPU: the chat model already fills most of the graphics card."""
    if "small" not in _WHISPER_MODEL_CACHE:
        from faster_whisper import WhisperModel
        if not os.path.isfile(os.path.join(WHISPER_DIR, "model.bin")):
            raise FileNotFoundError("the speech model is not on this computer (expected in %s)" % WHISPER_DIR)
        _WHISPER_MODEL_CACHE["small"] = WhisperModel(WHISPER_DIR, device="cpu", compute_type="int8", local_files_only=True)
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


# The message box draws every document as the same blank, unnamed tile. Each tile is given the icon and name from the line
# under the box (same order). Pictures keep their own thumbnail. If the counts differ, the tiles are left as drawn.
TILE_ICONS_JS = """() => {
  const paint = () => {
    const tiles = [...document.querySelectorAll('#wb-msg .thumbnail-item')];
    const items = [...document.querySelectorAll('#wb-attach .prose > span, #wb-attach > div > span')];
    tiles.forEach((tile, i) => {
      const item = tiles.length === items.length ? items[i] : null;
      const icon = item && !tile.querySelector('img') ? item.querySelector('img') : null;
      const want = icon ? 'url("' + icon.src + '")' : '';
      if ((tile.dataset.wbicon || '') === want) return;
      tile.dataset.wbicon = want;
      tile.style.backgroundImage = want;
      tile.style.backgroundRepeat = 'no-repeat';
      tile.style.backgroundPosition = 'center';
      tile.style.backgroundSize = '30px';
      tile.title = icon ? item.textContent.trim() : '';
      [...tile.querySelectorAll('svg')].filter(s => !s.closest('.delete-button')).forEach(s => { s.style.visibility = icon ? 'hidden' : ''; });
    });
  };
  new MutationObserver(paint).observe(document.body, {childList: true, subtree: true});
  paint();
}"""


# Dark mode: one round button, top right. Light unless this screen has saved "dark" (localStorage "bc-theme").
THEME_JS = r'''() => {
  if (document.getElementById('wb-theme')) return;
  const icon = (body) => '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + body + '</svg>';
  const moon = icon('<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>');
  const sun = icon('<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>');
  let dark = false;
  try { dark = localStorage.getItem('bc-theme') === 'dark'; } catch (e) {}
  const button = document.createElement('button');
  button.id = 'wb-theme';
  button.type = 'button';
  button.title = 'Dark mode';
  button.setAttribute('aria-label', 'Dark mode');
  const paint = () => {
    document.body.classList.toggle('dark', dark);
    button.setAttribute('aria-pressed', String(dark));
    button.innerHTML = dark ? sun : moon;
  };
  button.addEventListener('click', () => {
    dark = !dark;
    try { localStorage.setItem('bc-theme', dark ? 'dark' : 'light'); } catch (e) {}
    paint();
  });
  document.body.appendChild(button);
  paint();
  // Gradio sets the class from the computer's own theme, also when that changes later: the saved choice wins.
  new MutationObserver(() => { if (document.body.classList.contains('dark') !== dark) paint(); })
    .observe(document.body, {attributes: true, attributeFilter: ['class']});
}
'''


# Web-page paste into an EXT- line: see the comment inside.
PASTE_JS = r'''() => {
  // A research answer copied from a web page keeps its headings, tables and link addresses, as it does in Open WebUI.
  // Only when the box already holds an EXT- line; every other paste is left to the browser.
  const md = (node) => {
    if (node.nodeType === 3) return node.textContent.replace(/\s+/g, ' ');
    if (node.nodeType !== 1) return '';
    const tag = node.tagName;
    if (['SCRIPT', 'STYLE', 'BUTTON', 'SVG', 'NOSCRIPT', 'META', 'TITLE'].includes(tag)) return '';
    if (tag === 'PRE') return '\n\n```\n' + node.textContent.replace(/\n+$/, '') + '\n```\n\n';
    if (tag === 'TABLE') {
      const rows = [...node.querySelectorAll('tr')].map(tr => [...tr.children].map(c => md(c).replace(/\s*\n\s*/g, ' ').replace(/\|/g, '/').trim()));
      if (!rows.length) return '';
      const line = r => '| ' + r.join(' | ') + ' |';
      return '\n\n' + [line(rows[0]), line(rows[0].map(() => '---'))].concat(rows.slice(1).map(line)).join('\n') + '\n\n';
    }
    const inner = [...node.childNodes].map(md).join('');
    const t = inner.trim();
    if (/^H[1-6]$/.test(tag)) return '\n\n' + '#'.repeat(+tag[1]) + ' ' + t + '\n\n';
    if (tag === 'A') {
      const url = node.getAttribute('href') || '';
      if (!/^https?:/i.test(url)) return inner;
      return !t || t === url ? url : t + ' (' + url + ')';
    }
    if ((tag === 'B' || tag === 'STRONG') && t && !t.includes('\n') && !/font-weight:\s*(normal|400)/i.test(node.getAttribute('style') || '')) return ' **' + t + '** ';
    if (tag === 'LI') {
      const list = node.parentElement;
      const mark = list && list.tagName === 'OL' ? ([...list.children].indexOf(node) + 1) + '. ' : '- ';
      return '\n' + mark + t.replace(/\n+/g, '\n  ');
    }
    if (tag === 'BR') return '\n';
    if (tag === 'HR') return '\n\n---\n\n';
    if (['P', 'DIV', 'UL', 'OL', 'BLOCKQUOTE', 'SECTION', 'ARTICLE'].includes(tag)) return '\n\n' + inner + '\n\n';
    return inner;
  };
  // Cells copied from a spreadsheet arrive as text AND as a picture of the cells. Keep the text (the exact figures, tabs
  // kept) and drop the picture, which would otherwise be attached and read by the model.
  document.addEventListener('paste', (e) => {
    const box = e.target, data = e.clipboardData;
    if (!box || !box.matches || !box.matches('#wb-msg textarea') || !data) return;
    const text = data.getData('text/plain').replace(/\r/g, '').replace(/\n+$/, '');
    const picture = [...data.items].some(i => i.kind === 'file' && i.type.startsWith('image/'));
    if (!picture || !/^[^\n]*\t[^\n]*\n[^\n]*\t/m.test(text)) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    const head = box.value.slice(0, box.selectionStart), tail = box.value.slice(box.selectionEnd);
    const set = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;
    const lead = head && !head.endsWith('\n') ? '\n' : '';
    set.call(box, head + lead + text + tail);
    box.selectionStart = box.selectionEnd = (head + lead + text).length;
    box.dispatchEvent(new Event('input', { bubbles: true }));
  }, true);
  document.addEventListener('paste', (e) => {
    const box = e.target;
    if (!box || !box.matches || !box.matches('#wb-msg textarea') || !/^\s*EXT-/i.test(box.value)) return;
    const page = e.clipboardData && e.clipboardData.getData('text/html');
    if (!page) return;
    const body = new DOMParser().parseFromString(page, 'text/html').body;
    if (!body.querySelector('table, a[href^="http"], h1, h2, h3, li')) return;
    const text = md(body).replace(/[ \t]+\n/g, '\n').replace(/\n[ \t]+(?=[|#*])/g, '\n').replace(/\n{3,}/g, '\n\n').replace(/ {2,}(?=\S)/g, ' ').trim();
    if (!text) return;
    e.preventDefault();
    const head = box.value.slice(0, box.selectionStart), tail = box.value.slice(box.selectionEnd);
    const set = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;
    const lead = head && !head.endsWith('\n') ? '\n' : '';
    set.call(box, head + lead + text + tail);
    box.selectionStart = box.selectionEnd = (head + lead + text).length;
    box.dispatchEvent(new Event('input', { bubbles: true }));
  }, true);
}
'''


def build_page(client: chat_client.ChatClient) -> gr.Blocks:
    """
    Build the gradio page to be mounted in the frame.
    
    Parameters: 
        client (chat_client.ChatClient): The chat client running the application. 
    
    Returns:
        page (gr.Blocks): A Gradio page.
    """
    kui_theme, kui_styles = assets.load_theme("kaizen")
    
    """ List of currently supported models. """
    
    # V1.6: Auto-fetch the latest available NGC models
    model_list = fetch_ngc_models()
        # V1.7: Filter reasoning models out of Router/Grader dropdowns
    model_list_non_reasoning = [m for m in model_list if not is_reasoning_model(m)]
    with gr.Blocks(title="Business Copilot", css=open("/project/code/chatui/static/style.css").read()) as page:
        colours = ("blue", "red", "yellow", "blue", "green", "red")
        letters, n = [], 0
        for c in TITLE:
            letters.append(c if c == " " else '<span style="color:var(--g-%s)">%s</span>' % (colours[n % 6], html.escape(c)))
            n += c != " "
        gr.HTML('<h1 class="wb-word">%s</h1>' % "".join(letters))

        """ Keep state of which queries need to use NIMs vs API Endpoints. """
        
        router_use_nim = gr.State(LOCAL_LLM_ENABLED)
        retrieval_use_nim = gr.State(LOCAL_LLM_ENABLED)
        generator_use_nim = gr.State(LOCAL_LLM_ENABLED)
        hallucination_use_nim = gr.State(LOCAL_LLM_ENABLED)
        answer_use_nim = gr.State(LOCAL_LLM_ENABLED)

        """ Build the Chat Application. """
        
        with gr.Row(equal_height=True):

            # Left Column will display the chatbot
            with gr.Column(scale=16, min_width=350, elem_id="wb-left"):

                # Main chatbot panel. 
                with gr.Row(equal_height=True):
                    with gr.Column(min_width=350):
                        chatbot = gr.Chatbot(show_label=False, height=520, show_copy_button=True, elem_id="wb-chat",
                                             placeholder="## How can I help?\nAsk a question, or attach a file.")

                # Message box for user input
                with gr.Row(equal_height=True):
                    with gr.Column(scale=3, min_width=450):
                        msg = gr.MultimodalTextbox(
                            elem_id="wb-msg",
                            show_label=False,
                            placeholder="Ask, or attach files, pictures, audio or a prompt (.md)...",
                            file_types=["image", "audio", ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm"] + list(readers.SUPPORTED),
                            file_count="multiple",
                            container=False,
                            interactive=True,
                        )
                        attach_strip = gr.HTML("", elem_id="wb-attach")

                    with gr.Column(scale=1, min_width=150):
                        _ = gr.ClearButton([msg, chatbot], value="Clear Chat History", size="sm", elem_id="wb-clear")

                # V1.7: Mode selector toggle
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1, min_width=340):
                        mode_selector = gr.Dropdown(
                            elem_id="wb-mode",
                            choices=["💻 Local (Ollama)", "🌐 Remote (NVIDIA API Endpoints)"],
                            value="💻 Local (Ollama)",
                            label="Mode",
                            show_label=False,
                            container=False,
                            interactive=True,
                        )
                    with gr.Column(scale=3, min_width=300):
                        mode_banner = gr.Markdown(
                            value="💻 **Current Mode: Local (Ollama), checked by Business Copilot**",
                            elem_classes=["mode-banner"],
                        )
                        web_search_box = gr.Checkbox(value=False, visible=False, interactive=True,
                                                     label="Allow web search (Tavily): the Router decides; your question is then sent to Tavily")
                        send_files_box = gr.Checkbox(value=False, visible=False, interactive=True,
                                                     label="Send the file(s) attached to THIS message to NVIDIA. They leave this machine and are not checked. Never tick this for customer files")

                with gr.Row(elem_id="wb-inchat"):
                    external_btn = gr.Button("External answer", size="sm", elem_classes=["wb-chip"])
                    handover_btn = gr.Button("Summarise and hand over", size="sm", elem_classes=["wb-chip"])
                with gr.Row(elem_id="wb-starters"):
                    starters = [
                        (gr.Button("Build a chart - for a board slide or Power BI", size="sm", elem_classes=["wb-chip"]),
                         "I want a chart. Ask me for the data, then draw it and give me the steps to build the same chart in Power BI."),
                        (gr.Button("Draft a client email - from a few points", size="sm", elem_classes=["wb-chip"]),
                         "I want to draft an email to a client. Ask me for the points, the tone and what I need them to do."),
                    ]

                attached_files = gr.HTML(filetypes.panel(database.library()))

                # Download Report Row
                with gr.Row():
                    download_file = gr.File(label="Download Latest Report", interactive=False, elem_id="wb-download")

            # Hidden column to be rendered when the user collapses all settings.
            with gr.Column(scale=1, min_width=100, visible=False) as hidden_settings_column:
                show_settings = gr.Button(value="< Expand", size="sm")
            
            # Right column to display all relevant settings
            with gr.Column(scale=12, min_width=350, elem_id="wb-right") as settings_column:
                with gr.Tabs(selected=0) as settings_tabs:

                    with gr.TabItem("Quickstart", id=0) as instructions_tab:
                        
                        # Diagram of the agentic websearch RAG workflow
                        with gr.Row():
                            agentic_flow = gr.Image("/project/code/chatui/static/agentic-flow.png", 
                                                    show_label=False,
                                                    show_download_button=False,
                                                    interactive=False, visible=False)

                        with gr.Column():
                            step_1_btn = gr.Button("Step 1: Submit a sample query", elem_id="rag-inputs")
                            step_1 = gr.Markdown(
                                """
                                ### Purpose: Generate and evaluate a generic response&nbsp;<ins>without</ins>&nbsp;RAG

                                * Answers come from the local model through the Business Copilot checks (secret ``BC_GATEWAY_TOKEN``).
                                * Type a question in the box on the left-hand side of the window and send it.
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

                                * Send the same question as in Step 1.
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
                                        model_router = gr.Dropdown(model_list_non_reasoning, allow_custom_value=True, 
                                                                value=ROUTER_MODEL,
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
                                        model_retrieval = gr.Dropdown(model_list_non_reasoning, allow_custom_value=True, 
                                                                            value=NANO,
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
                                        model_generator = gr.Dropdown(model_list, allow_custom_value=True,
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
                                        model_hallucination = gr.Dropdown(model_list_non_reasoning, allow_custom_value=True, 
                                                                                value=GRADER_MODEL,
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
                                        model_answer = gr.Dropdown(model_list_non_reasoning, allow_custom_value=True, 
                                                                        value=GRADER_MODEL,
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
                            - Webpages: switched off (this machine is not connected to the web for your questions)
                            - Files: Word, PDF, Excel, PowerPoint, email, zip and text files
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
                                                          file_types=list(readers.SUPPORTED), 
                                                          file_count="multiple")
                                docs_clear = gr.Button(value="Clear Context")
                                context_files_display = gr.HTML(
                                    value=filetypes.panel(database.library()) or "No documents in context.",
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

        def _refresh_attached():
            return filetypes.panel(database.library())

        def _list_context_files():
            """Markdown list of the attached files."""
            return filetypes.panel(database.library()) or "No documents in context."


        def _upload_documents_files(files, progress=gr.Progress()):
            progress(0.25, desc="Initializing Task")
            time.sleep(0.75)
            progress(0.5, desc="Uploading Docs")
            
            database.upload_files(files)
            for _name, _reason in database.LOAD_FAILURES:
                gr.Warning(f"Could not read {_name}: {_reason}. It was NOT added to the context.")
            progress(0.75, desc="Cleaning Up")
            time.sleep(0.75)
            return {
                url_docs_clear: gr.update(value="Clear Docs", variant="secondary", interactive=True),
                docs_clear: gr.update(value="Clear Docs", variant="secondary", interactive=True),
                agentic_flow: gr.update(visible=False),
                context_files_display: gr.update(value=_list_context_files()),
                docs_upload: gr.update(value=None),
            }

        def _upload_documents(docs: str, progress=gr.Progress()):
            gr.Warning("Loading web pages is switched off: nothing on this machine is fetched from the web.")
            return {
                url_docs_upload: gr.update(value="Web pages are switched off", variant="secondary", interactive=False),
                url_docs_clear: gr.update(interactive=True),
                docs_clear: gr.update(interactive=True),
                agentic_flow: gr.update(visible=False),
            }

        def _clear_documents(progress=gr.Progress()):
            progress(0.25, desc="Initializing Task")
            time.sleep(0.75)
            progress(0.5, desc="Clearing Context")
            database.clear()
            progress(0.75, desc="Cleaning Up")
            time.sleep(0.75)
            return {
                url_docs_upload: gr.update(value="Add to Context", variant="secondary", interactive=True),
                url_docs_clear: gr.update(value="Context Cleared", variant="primary", interactive=False),
                docs_upload: gr.update(value=None),
                docs_clear: gr.update(value="Context Cleared", variant="primary", interactive=False),
                agentic_flow: gr.update(visible=False),
                context_files_display: gr.update(value="No documents in context."),
            }

        url_docs_upload.click(_upload_documents, [url_docs], [url_docs_upload, url_docs_clear, docs_clear, agentic_flow])
        for event in (url_docs_clear.click(_clear_documents, [], [url_docs_upload, url_docs_clear, docs_upload, docs_clear, agentic_flow, context_files_display]),
                      docs_upload.upload(_upload_documents_files, [docs_upload], [url_docs_clear, docs_clear, agentic_flow, context_files_display, docs_upload]),
                      docs_clear.click(_clear_documents, [], [url_docs_upload, url_docs_clear, docs_upload, docs_clear, agentic_flow, context_files_display])):
            event.then(_refresh_attached, None, attached_files)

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
        
# Attachments: documents join the library, pictures and audio go with this question. Nothing is dropped silently.
        def _multimodal_router(multimodal_value, *rag_args):
            send_files, rag_args = rag_args[-1], rag_args[:-1]
            if isinstance(multimodal_value, dict):
                text = (multimodal_value.get("text") or "").strip()
                files = multimodal_value.get("files") or []
            else:
                text, files = str(multimodal_value or "").strip(), []
            chat_history = rag_args[-1] if rag_args else []
            label = text or "[Files uploaded]"

            def show(reply):
                return (gr.update(value={"text": "", "files": []}), chat_history + [[label, reply]],
                        gr.update(), gr.update(value=None))

            remote = len(rag_args) >= 3 and "Remote" in (rag_args[-3] or "")
            if files and remote and not send_files:
                yield show("⚠ **Files are not sent to the hosted service unless you tick the box for this message.** "
                           "Nothing was sent. Tick it, or switch Mode to Local.")
                return

            def refuse(reply):                       # what was typed or attached stays in the box
                return (gr.update(), chat_history + [[label, reply]], gr.update(), gr.update())

            if files and governed.is_handover(text):
                yield refuse("\u26a0 A handover is written from this chat only, so the attached file would not be used. "
                             "Nothing was sent. Remove the file, or send it in a separate message first.")
                return

            if governed.is_external(text):
                if remote:
                    yield show("\u26a0 External answers work in Local mode only. Nothing was sent. Switch Mode to Local.")
                    return
                if files and governed.external_ids(text) > 1:
                    yield refuse("\u26a0 An attached file can answer only one request, and this message quotes more than one "
                                 "ID. Nothing was sent. Send one ID with its file at a time.")
                    return
                attached = []
                for f in files:                        # a file here is the answer itself: not added to the library
                    path = (f.get("path") or "") if isinstance(f, dict) else str(f)
                    name = (f.get("orig_name") or f.get("name") or os.path.basename(path)) if isinstance(f, dict) else os.path.basename(path)
                    try:
                        attached.append((name, readers.read_text(path)))
                    except Exception as exc:
                        yield show("\u26a0 The attached answer could not be read (%s: %s). Nothing was sent." % (name, str(exc)[:200]))
                        return
                yield from _my_build_stream(text, *rag_args, answer_files=attached)
                return

            audio_exts = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".aac", ".opus")
            pictures, audio, documents, prompts, problems = [], [], [], [], []
            for f in files:
                if isinstance(f, dict):
                    path = f.get("path") or ""
                    name = (f.get("orig_name") or f.get("name") or os.path.basename(path)).lower()
                else:
                    path, name = str(f), str(f).lower()
                if name.endswith(readers.PICTURES):
                    pictures.append(path)
                elif name.endswith(audio_exts):
                    audio.append(path)
                elif name.endswith(".md"):               # a prompt file: its text is part of the request
                    try:
                        with open(path, encoding="utf-8") as fh:
                            prompts.append(fh.read())
                    except (OSError, UnicodeDecodeError) as e:
                        problems.append(f"{os.path.basename(path)}: {e}")
                elif name.endswith(readers.SUPPORTED):
                    documents.append(path)
                else:
                    problems.append(f"{os.path.basename(path)}: unsupported file type")

            added_notes = []
            sending = []                               # (name, text) of files the user chose to send to NVIDIA
            if files and remote:
                if pictures:
                    yield show("⚠ Pictures cannot be sent to the hosted service. Nothing was sent.")
                    return
                for path in documents:                 # read here; not added to the local library
                    try:
                        sending.append((os.path.basename(path), readers.read_text(path)))
                    except Exception as exc:
                        problems.append(f"{os.path.basename(path)}: {str(exc)[:200]}")
                documents = []
            if documents:
                yield show("\u23f3 Reading your file(s)...")
                database.upload_files(documents)
                problems += [f"{n}: {r}" for n, r in database.LOAD_FAILURES]
            if problems:
                yield show("⚠ **Not every file could be read, so I have stopped here:**\n"
                           + "\n".join("- " + x for x in problems)
                           + "\n\nAn answer written from only some of your files could mislead you.")
                return
            if audio:
                if len(audio) > 1:
                    yield show("⚠ Send one audio file at a time. No answer was produced.")
                    return
                yield show("\u23f3 Transcribing audio locally...")
                transcript = _transcribe_audio_with_whisper(audio[0])
                if transcript.startswith("[Audio transcription failed"):
                    yield show("⚠ " + transcript + " No answer was produced.")
                    return
                if remote:
                    sending.append(("audio transcript", transcript))
                    transcript = ""
                text = f"{text or 'Summarise this audio.'}\n\nAudio transcript (machine-made):\n{transcript}"
                added_notes.append("Your audio was turned into text by a speech model, which can mishear names and figures. "
                                   "Figures from it count as your input in the receipt, so check this transcript: \"%s\"" % transcript)
            if prompts:
                text += "\n\n=== STRICT INSTRUCTIONS ===\n" + "\n".join(prompts)
            if not text:
                text = ("Describe this image in detail." if pictures
                        else "Summarise the attached documents." if documents else "")
            if remote:
                prompts_text = "\n".join(prompts)
                if prompts_text:
                    sending.append(("instructions (.md)", prompts_text))
                text = text.split("\n\nAudio transcript")[0].split("\n\n=== STRICT INSTRUCTIONS ===")[0] or "Summarise the attached files."
                added_notes = []
            yield from _my_build_stream(text, *rag_args, pictures=pictures, extra_notes=added_notes, hosted_files=sending)


        _my_build_stream = functools.partial(_stream_predict, client)

        page.load(_refresh_attached, None, attached_files)
        page.load(None, None, None, js=TILE_ICONS_JS)
        page.load(None, None, None, js=PASTE_JS)
        page.load(None, None, None, js=THEME_JS)
        msg.change(lambda v: filetypes.strip([f.get("path", "") if isinstance(f, dict) else str(f)
                                             for f in ((v or {}).get("files") or [])]), [msg], [attach_strip], queue=False)

        def _fill(words):
            def fill(current):
                busy = isinstance(current, dict) and ((current.get("text") or "").strip() or current.get("files"))
                return gr.update() if busy else gr.update(value={"text": words, "files": []})
            return fill

        external_btn.click(_fill("EXT-____-__-__: "), [msg], [msg])
        for button, words in starters:
            button.click(_fill(words), [msg], [msg])

        def _send(*args):
            history = args[-2] or []                 # the chat as it stood when this was sent
            if history and governed.is_running(history[-1][1]):
                gr.Warning("An answer is still being written. Wait for it to finish, then send again "
                           "(or press Clear Chat History if it is stuck).")
                yield (gr.update(),) * 4
                return
            first = True
            for out in _multimodal_router(*args):    # clear the box once, not on every progress line
                yield out if first else (gr.update(),) + tuple(out[1:])
                first = False

        def _send_handover(*args):
            for out in _send(*args):
                yield (gr.update(),) + tuple(out[1:])       # whatever is typed in the box stays there

        handover_btn.click(_send_handover, [gr.State({"text": governed.HANDOVER, "files": []})] + [model_generator,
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
                               mode_selector,
                               web_search_box,
                               chatbot, gr.State(False)],
                           [msg, chatbot, actions, download_file])

        sent = msg.submit(
            _send, [msg, 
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
                               mode_selector,
                               web_search_box,
                               chatbot,
                               send_files_box], [msg, chatbot, actions, download_file]
        )
        sent.then(_refresh_attached, None, attached_files)
        sent.then(lambda: gr.update(value=False), None, send_files_box)      # consent is for one message only
        mode_selector.change(lambda m: gr.update(visible="Remote" in m, value=False), [mode_selector], [send_files_box])

        # V1.7: Mode selector change handler
        def _switch_mode(selected_mode: str):
            is_remote = "Remote" in selected_mode
            local_router = LOCAL_LLM_MODEL
            local_generator = LOCAL_LLM_MODEL
            live = hosted.models() if is_remote else []
            def pick(wanted):
                value = wanted if not live or wanted in live else SUPER if SUPER in live else live[0]
                return gr.update(choices=live or model_list, value=value)
            if is_remote:
                return (
                    False, False, False, False, False,
                    pick(ROUTER_MODEL),
                    pick(NANO),
                    pick(GENERATOR_MODEL),
                    pick(GRADER_MODEL),
                    pick(GRADER_MODEL),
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
                    gr.update(value="🌐 **Current Mode: Remote (NVIDIA). What you type leaves this machine and answers "
                                    "are NOT checked. Files and your library are never sent.**"),
                    gr.update(visible=True, value=True),
                )
            else:
                return (
                    True, True, True, True, True,
                    pick(ROUTER_MODEL),
                    pick(NANO),
                    pick(GENERATOR_MODEL),
                    pick(GRADER_MODEL),
                    pick(GRADER_MODEL),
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
                    gr.update(value="💻 **Current Mode: Local (Ollama), checked by Business Copilot**"),
                    gr.update(visible=False, value=False),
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
                web_search_box,
            ],
        )

        # The Models tab's "API Endpoints" / "Self-Hosted" choice for the generator means the same thing as Mode.
        generator_api.select(lambda: "🌐 Remote (NVIDIA API Endpoints)", [], [mode_selector])
        generator_nim.select(lambda: "💻 Local (Ollama)", [], [mode_selector])

    page.queue()
    return page

""" This helper function verifies that a user query is nonempty. """

def valid_input(query: str):
    return False if query.isspace() or query is None or query == "" or query == '' else True


""" This helper function executes and generates a response to the user query. """
def _step(started, text):
    """One line in the Actions Console: when, how long since the question arrived, and what happened. Never the
    question, the answer or file contents."""
    now = time.time()
    print("[Step] %s UTC +%4.0fs  %s" % (time.strftime("%H:%M:%S", time.gmtime(now)), now - started,
                                       " ".join(str(text).split())[:240]))


def _stream_predict(
    client: chat_client.ChatClient,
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
    mode: str,
    web_search: bool,
    chat_history: List[Tuple[str, str]],
    pictures=None,
    extra_notes=(),
    hosted_files=(),
    answer_files=(),
) -> Any:

    """One question. The answer comes only from the Business Copilot gateway; any failure shows an error."""
    cleared = gr.update(value={"text": "", "files": []})
    started = time.time()

    def show(reply, trace=gr.update(), report=None):
        return (cleared, chat_history + [[question, reply]], trace, gr.update(value=report))

    if not valid_input(question):
        yield show("*** ERR: Unable to process query. Query cannot be empty. ***")
        return
    if "Remote" in (mode or "") and (governed.is_external(question) or governed.is_handover(question)):
        yield show("\u26a0 External answers and handovers work in Local mode only. Nothing was sent. Switch Mode to Local.")
        return
    if "Remote" in (mode or ""):
        print(f"[Query] Hosted mode: sending a question of {len(question)} characters to NVIDIA")
        try:
            yield show("⏳ Asking NVIDIA's hosted service...")
            if pictures or extra_notes:
                raise hosted.HostedError("Hosted mode takes typed text only. Nothing was sent.")
            roles = {"router": model_router, "retrieval": model_retrieval, "generator": model_generator,
                     "hallucination": model_hallucination, "answer": model_answer}
            texts = {"router": prompt_router, "retrieval": prompt_retrieval, "generator": prompt_generator,
                     "hallucination": prompt_hallucination, "answer": prompt_answer}
            stages = []
            _step(started, "Hosted models: " + ", ".join("%s=%s" % (r, m.split("/")[-1]) for r, m in roles.items()))
            if hosted_files:
                _step(started, "Sending %d file(s), %d characters, to NVIDIA" % (len(hosted_files), sum(len(t) for _, t in hosted_files)))
            for kind, text in hosted.run(question, roles, texts, chat_history, bool(web_search), hosted_files):
                if kind == "note":
                    stages.append(text)
                    _step(started, text)
                    yield show("⏳ " + text, gr.update(value={"stages": stages}))
                else:
                    for line in text.split("**What each role did")[-1].split("\n"):
                        if line.startswith("- ") and "What each role did" in text:
                            _step(started, line[2:])
                    _step(started, "Answer delivered (%d characters, NOT CHECKED)" % len(text))
                    yield show(governed.safe_markdown(text))
        except hosted.HostedError as e:
            print(f"[Query] ✗ {e}")
            yield show("⚠ " + str(e))
        except Exception as e:
            traceback.print_exc()
            yield show(f"⚠ The question could not be processed ({type(e).__name__}). No answer was produced.")
        return
    model = (nim_generator_id or "").strip() or LOCAL_LLM_MODEL
    print("\n[Query] ────────────────────────────────────────────")
    print(f"[Query] Processing a question ({len(question)} characters)")
    try:
        yield show("⏳ Working on it...")
        _step(started, "Local model %s; %d file(s) in context" % (model, len(database.library())))
        notes, reply = [], None
        for kind, text in governed.answer(model, question, chat_history, pictures, extra_notes, answer_files):
            if kind == "note":
                notes.append(text)
                _step(started, text)
                yield show("⏳ " + text, gr.update(value={"stages": notes}))
            else:
                reply = text
        _step(started, "Trust receipt: " + ("present" if "Trust receipt" in reply else "none"))
        print("[Query] ✓ Checked answer delivered")
        yield show(reply)
    except governed.GatewayError as e:
        print(f"[Query] ✗ {e}")
        yield show("⚠ " + str(e))
    except Exception as e:
        traceback.print_exc()
        yield show(f"⚠ The question could not be processed ({type(e).__name__}). No answer was produced.")


_support_matrix_cache = None

def load_gpu_support_matrix() -> Dict:
    global _support_matrix_cache
    if _support_matrix_cache is None:
        matrix_path = os.path.join(os.path.dirname(__file__), '..', '..', 'nim_gpu_support_matrix.json')
        with open(matrix_path, 'r') as f:
            _support_matrix_cache = json.load(f)
    return _support_matrix_cache