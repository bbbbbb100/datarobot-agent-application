# Copyright 2025 DataRobot, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json
import re
from typing import Any, Optional, Union

from datarobot_genai.core.agents import (
    make_system_prompt,
)
from datarobot_genai.langgraph.agent import LangGraphAgent
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_litellm.chat_models import ChatLiteLLM
from langgraph.graph import END, START, MessagesState, StateGraph

from agent.system_prompt import system_prompt
from agent.config import Config


class MyAgent(LangGraphAgent):
    """MyAgent is a custom agent that uses Langgraph to generate PRDs.
    It utilizes DataRobot's LLM Gateway or a specific deployment for language model interactions.
    The agent has a planner that gathers and summarizes documents from Google Drive, then a
    writer that presents the generated PRD to the user.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: Optional[str] = None,
        verbose: Optional[Union[bool, str]] = True,
        timeout: Optional[int] = 90,
        **kwargs: Any,
    ):
        """Initializes the MyAgent class with API key, base URL, model, and verbosity settings.

        Args:
            api_key: Optional[str]: API key for authentication with DataRobot services.
                Defaults to None, in which case it will use the DATAROBOT_API_TOKEN environment variable.
            api_base: Optional[str]: Base URL for the DataRobot API.
                Defaults to None, in which case it will use the DATAROBOT_ENDPOINT environment variable.
            model: Optional[str]: The LLM model to use.
                Defaults to None.
            verbose: Optional[Union[bool, str]]: Whether to enable verbose logging.
                Accepts boolean or string values ("true"/"false"). Defaults to True.
            timeout: Optional[int]: How long to wait for the agent to respond.
                Defaults to 90 seconds.
            **kwargs: Any: Additional keyword arguments passed to the agent.
                Contains any parameters received in the CompletionCreateParams.

        Returns:
            None
        """
        super().__init__(
            api_key=api_key,
            api_base=api_base,
            model=model,
            verbose=verbose,
            timeout=timeout,
            **kwargs,
        )
        self.config = Config()
        self.default_model = self.config.llm_default_model
        if model in ("unknown", "datarobot-deployed-llm"):
            self.model = self.default_model

    @property
    def workflow(self) -> StateGraph[MessagesState]:
        langgraph_workflow = StateGraph[
            MessagesState, None, MessagesState, MessagesState
        ](MessagesState)
        langgraph_workflow.add_node("agent_node", self.agent_node)
        langgraph_workflow.add_node("cleanup_node", self._cleanup_output)
        langgraph_workflow.add_edge(START, "agent_node")
        langgraph_workflow.add_edge("agent_node", "cleanup_node")
        langgraph_workflow.add_edge("cleanup_node", END)
        return langgraph_workflow  # type: ignore[return-value]

    @property
    def prompt_template(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an Expert Product Manager who generates Product Requirements "
                    "Documents (PRDs) from project files stored in Google Drive. "
                    "Chat history is provided via {chat_history} "
                    "(it may be empty). Use it when helpful to stay consistent across turns.",
                ),
                (
                    "user",
                    "{user_prompt_content}",
                ),
            ]
        )

    def llm(
        self,
        auto_model_override: bool = True,
    ) -> ChatLiteLLM:
        """Returns the ChatLiteLLM to use for a given model.

        If a `self.model` is provided, it will be used. Otherwise, the default model will be used.
        If auto_model_override is True, it will try and use the model specified in the request
        but automatically back out to the default model if the LLM Gateway is not configured

        Args:
            auto_model_override: Optional[bool]: If True, it will try and use the model
                specified in the request but automatically back out if the LLM Gateway is
                not available.

        Returns:
            ChatLiteLLM: The model to use.
        """
        api_base = self.litellm_api_base(self.config.llm_deployment_id)
        model = self.model or self.default_model
        if auto_model_override and not self.config.use_datarobot_llm_gateway:
            model = self.default_model
        if self.verbose:
            print(f"Using model: {model}")

        config = {
            "model": model,
            "api_base": api_base,
            "api_key": self.api_key,
            "timeout": self.timeout,
            "streaming": True,
            "max_retries": 3,
            "max_tokens": 16384,
        }

        if not self.config.use_datarobot_llm_gateway and self._identity_header:
            config["model_kwargs"] = {"extra_headers": self._identity_header}  # type: ignore[assignment]

        return ChatLiteLLM(**config)

    @property
    def agent_node(self) -> Any:
        return create_agent(
            self.llm(),
            tools=self.mcp_tools,
            system_prompt=make_system_prompt(system_prompt),
            name="PRD Generator",
        )

    @staticmethod
    def _cleanup_output(state: MessagesState) -> MessagesState:
        """Extract prd_markdown from JSON if present, then clean up formatting."""
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return state

        text = MyAgent._content_to_text(last.content)
        if not text:
            return state

        # If the LLM returned raw JSON instead of extracting prd_markdown, do it here
        text = MyAgent._extract_prd_markdown(text)
        # Replace literal backslash-escaped sequences that the LLM may emit
        text = text.replace("\\r\\n", "\n")
        text = text.replace("\\n", "\n")
        text = text.replace("\\t", " ")
        text = text.replace("\\r", "")
        # Replace actual carriage returns and tabs
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        text = text.replace("\t", "    ")
        # Collapse excessive blank lines (3+) but preserve single blank lines
        # needed for markdown structure (paragraphs, tables, section breaks)
        text = re.sub(r"\n([ \t]*\n){2,}", "\n\n", text)
        # Remove trailing whitespace on each line
        text = re.sub(r"[ ]+$", "", text, flags=re.MULTILINE)
        text = text.strip()
        # Hard cap at ~10 pages (~3000 chars/page) to accommodate full PRD templates
        max_chars = 30000
        if len(text) > max_chars:
            text = text[:max_chars].rsplit("\n", 1)[0]
        state["messages"][-1] = AIMessage(content=text)
        return state

    @staticmethod
    def _content_to_text(content: Any) -> str:
        """Normalize LangChain message content variants into plain text."""
        if isinstance(content, str):
            return content

        if isinstance(content, dict):
            return json.dumps(content, ensure_ascii=False)

        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                    continue

                if not isinstance(item, dict):
                    parts.append(str(item))
                    continue

                # LangChain content blocks commonly use {"type": "text", "text": "..."}
                text_item = item.get("text")
                if isinstance(text_item, str):
                    parts.append(text_item)
                    continue

                # Fallback for non-text blocks or tool-style payloads
                parts.append(json.dumps(item, ensure_ascii=False))

            return "\n".join(part for part in parts if part)

        return str(content)

    @staticmethod
    def _extract_prd_markdown(text: str) -> str:
        """If text is JSON (or contains a JSON block) with a 'prd_markdown' key, return that value."""
        # Try parsing the entire text as JSON
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "prd_markdown" in data:
                return str(data["prd_markdown"])
        except (json.JSONDecodeError, ValueError):
            pass

        # Try extracting a JSON block from a code fence
        json_match = re.search(r"```(?:json)?\s*(\{.+?\})\s*```", text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                if isinstance(data, dict) and "prd_markdown" in data:
                    return str(data["prd_markdown"])
            except (json.JSONDecodeError, ValueError):
                pass

        # Try finding any top-level JSON object in the text
        brace_match = re.search(r"\{[^{}]*\"prd_markdown\"[^{}]*\}", text, re.DOTALL)
        if not brace_match:
            # Try matching nested JSON objects
            brace_match = re.search(r"\{.*\"prd_markdown\".*\}", text, re.DOTALL)
        if brace_match:
            try:
                data = json.loads(brace_match.group(0))
                if isinstance(data, dict) and "prd_markdown" in data:
                    return str(data["prd_markdown"])
            except (json.JSONDecodeError, ValueError):
                pass

        return text
