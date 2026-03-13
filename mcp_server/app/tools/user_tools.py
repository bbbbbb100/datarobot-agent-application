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

import io
import logging
import re
from datetime import date
from typing import Annotated

from datarobot.models.genai.agent.auth import ToolAuth
from datarobot_genai.core.utils.auth import AsyncOAuthTokenProvider
from datarobot_genai.drmcp import dr_mcp_tool  # noqa: F401
from datarobot_genai.drmcp.core.auth import must_get_auth_context
from docx import Document
from fastmcp.exceptions import ToolError
from fastmcp.tools.tool import ToolResult
from pptx import Presentation
from pypdf import PdfReader

from app.core.google_drive import fetch_file_by_name, fetch_folder_files, upload_file

logger = logging.getLogger(__name__)

GOOGLE_DRIVE_TEMPLATE_NAME = "PRD_Template_Revised.md"
DEFAULT_PROJECT_FOLDER = "MTQ"
DEFAULT_MAX_CHARS_PER_FILE = 0


def _extract_text_from_pdf(raw: bytes) -> str:
    """Extract text from raw PDF bytes."""
    reader = PdfReader(io.BytesIO(raw))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def _extract_text_from_docx(raw: bytes) -> str:
    """Extract text from raw DOCX bytes."""
    doc = Document(io.BytesIO(raw))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()


def _extract_text_from_pptx(raw: bytes) -> str:
    """Extract text from raw PPTX bytes."""
    prs = Presentation(io.BytesIO(raw))
    parts: list[str] = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = paragraph.text.strip()
                    if text:
                        parts.append(text)
    return "\n".join(parts).strip()


def _parse_file_content(name: str, raw: bytes) -> str:
    """Parse file bytes into text based on file extension."""
    lower_name = name.lower()
    if lower_name.endswith(".pdf"):
        return _extract_text_from_pdf(raw)
    if lower_name.endswith(".docx"):
        return _extract_text_from_docx(raw)
    if lower_name.endswith(".pptx"):
        return _extract_text_from_pptx(raw)
    # Text-like files: .md, .txt, .csv, .json, .xml, etc.
    try:
        return raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        logger.warning("Skipping binary file: %s", name)
        return ""

def _clean_lines(text: str) -> list[str]:
    """Split text into non-empty, stripped lines."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def _normalize_key(value: str) -> str:
    """Normalize free-form keys for fuzzy matching."""
    lowered = value.lower().replace("_", " ")
    return " ".join(re.findall(r"[a-z0-9]+", lowered))


def _tokenize(value: str) -> set[str]:
    """Tokenize text into normalized words."""
    return set(re.findall(r"[a-z0-9]+", value.lower()))


def _to_bullets(text: str) -> list[str]:
    """Convert free-form input into normalized bullet points."""
    lines = _clean_lines(text)
    normalized: list[str] = []
    for line in lines:
        normalized.append(line.lstrip("- ").strip())
    return normalized


def _markdown_bullets(items: list[str], fallback: str) -> str:
    """Render bullets as markdown or fallback text when empty."""
    if not items:
        return f"- {fallback}"
    return "\n".join(f"- {item}" for item in items)


def _apply_template(template_markdown: str, replacements: dict[str, str]) -> str:
    """Apply simple token replacement for known placeholders in template markdown."""
    rendered = template_markdown
    for key, value in replacements.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
        rendered = rendered.replace(f"[[{key}]]", value)
        rendered = rendered.replace(f"[{key}]", value)
        rendered = rendered.replace(f"\\[{key}\\]", value)
    return rendered


def _build_summary(
    product_name: str,
    problem_statement: str,
    goals: list[str],
    users: list[str],
) -> str:
    """Create a concise 3-sentence summary aligned to template guidance."""
    target_user_text = users[0] if users else "target users"
    business_outcome = goals[0] if goals else "improve outcomes and execution speed"
    return (
        f"{product_name} is an AI solution designed for {target_user_text}. "
        f"It addresses the core problem: {problem_statement}. "
        f"We are building this now to deliver measurable business impact, starting with {business_outcome}."
    )


def _parse_markdown_sections(markdown_text: str) -> dict[str, str]:
    """Parse markdown into {heading_title: section_body} map."""
    lines = markdown_text.splitlines()
    heading_pattern = re.compile(r"^(#{1,6})\s+(.*)\s*$")
    sections: dict[str, str] = {}
    current_title: str | None = None
    current_body: list[str] = []

    for line in lines:
        match = heading_pattern.match(line)
        if match:
            if current_title is not None:
                sections[current_title] = "\n".join(current_body).strip()
            title = re.sub(r"[*`]+", "", match.group(2)).strip()
            current_title = title
            current_body = []
            continue
        if current_title is not None:
            current_body.append(line)

    if current_title is not None:
        sections[current_title] = "\n".join(current_body).strip()

    return sections


def _best_section_match(title: str, context_sections: dict[str, str]) -> str:
    """Return best-matching context section content for a template heading."""
    wanted_tokens = _tokenize(_normalize_key(title))
    if not wanted_tokens:
        return ""

    best_score = 0.0
    best_body = ""
    for section_title, section_body in context_sections.items():
        candidate_tokens = _tokenize(_normalize_key(section_title))
        if not candidate_tokens:
            continue
        overlap = len(wanted_tokens & candidate_tokens)
        score = overlap / max(len(wanted_tokens), 1)
        if score > best_score:
            best_score = score
            best_body = section_body

    if best_score >= 0.5:
        return best_body.strip()
    return ""


def _build_value_sources(
    values: dict[str, str],
    context_sections: dict[str, str],
) -> dict[str, str]:
    """Build normalized replacement sources from args and context headings."""
    sources: dict[str, str] = {}

    for key, value in values.items():
        cleaned = value.strip()
        if not cleaned:
            continue
        sources[_normalize_key(key)] = cleaned

    for heading, body in context_sections.items():
        cleaned = body.strip()
        if not cleaned:
            continue
        sources[_normalize_key(heading)] = cleaned

    return sources


def _resolve_token(token: str, sources: dict[str, str], fallback_text: str) -> str:
    """Resolve a template token using dynamic sources and fuzzy matching."""
    token_key = _normalize_key(token)
    if token_key in sources:
        return sources[token_key]

    token_words = _tokenize(token_key)
    best_value = ""
    best_score = 0.0
    for source_key, source_value in sources.items():
        source_words = _tokenize(source_key)
        if not source_words:
            continue
        overlap = len(token_words & source_words)
        # If all source-key words appear in the token, treat as a strong match
        if source_words.issubset(token_words):
            score = 1.0
        else:
            score = overlap / max(len(token_words), 1)
        if score > best_score:
            best_score = score
            best_value = source_value

    if best_score >= 0.5:
        return best_value
    if "date" in token_key:
        return date.today().isoformat()
    return fallback_text


def _replace_all_bracket_tokens(
    markdown_text: str,
    sources: dict[str, str],
    fallback_text: str,
) -> str:
    """Replace [token] and escaped bracket placeholders dynamically.

    Skips markdown links ([text](url)), table alignment rows (| :---- |),
    and image references (![alt](src)).
    """
    # Match [token] but not markdown links [text](url) or images ![alt](src)
    pattern = re.compile(r"(?<!!)\\?\[([^\[\]\n]+)\\?\](?!\s*\()")

    def replacer(match: re.Match[str]) -> str:
        token = match.group(1).strip()
        # Skip table alignment markers like :----, :----:, ----
        if re.fullmatch(r":?-{2,}:?", token):
            return match.group(0)
        return _resolve_token(token, sources, fallback_text)

    return pattern.sub(replacer, markdown_text)


def _is_structural_line(line: str) -> bool:
    """Return True if line is a structural template element that must be preserved."""
    stripped = line.strip()
    return bool(
        re.match(r"^\|.*\|\s*$", stripped)   # table row
        or re.match(r"^#{1,6}\s+", stripped)   # sub-heading
        or re.match(r"^---+\s*$", stripped)     # horizontal rule
    )


def _fill_template_sections_from_context(
    template_markdown: str,
    context_sections: dict[str, str],
    fallback_text: str,
) -> str:
    """Fill template placeholder areas with matching context, preserving formatting.

    Tables, sub-headings, horizontal rules, and other structural elements in the
    template are kept in their original positions. Only standalone placeholder
    lines (bracket-wrapped tokens on their own line) are replaced within
    sections that contain structural elements.
    """
    lines = template_markdown.splitlines()
    heading_pattern = re.compile(r"^(#{1,6})\s+(.*)\s*$")
    headings: list[tuple[int, str]] = []

    for idx, line in enumerate(lines):
        match = heading_pattern.match(line)
        if match:
            title = re.sub(r"[*`]+", "", match.group(2)).strip()
            headings.append((idx, title))

    if not headings:
        return template_markdown

    output_lines = lines[:]
    offset = 0

    for i, (start_idx, title) in enumerate(headings):
        next_start = headings[i + 1][0] if i + 1 < len(headings) else len(lines)
        body_start = start_idx + 1
        body_end = next_start
        best_body = _best_section_match(title, context_sections)
        if not best_body:
            continue

        existing_body = lines[body_start:body_end]
        has_structure = any(_is_structural_line(ln) for ln in existing_body)

        if has_structure:
            # Section contains tables / sub-headings / hrules — only replace
            # standalone placeholder lines so structural formatting is kept.
            placeholder_re = re.compile(
                r"^\s*\\?\[(?!.*\]\s*\()[^\[\]\n]+\\?\]\s*$"
            )
            adj_start = body_start + offset
            for j, body_line in enumerate(existing_body):
                if placeholder_re.match(body_line) and not body_line.strip().startswith("|"):
                    target_idx = adj_start + j
                    replacement = best_body.splitlines()
                    output_lines[target_idx : target_idx + 1] = replacement
                    offset += len(replacement) - 1
                    break
        else:
            # No structural content — safe to replace the entire body.
            current_slice_start = body_start + offset
            current_slice_end = body_end + offset
            replacement_lines = ["", *best_body.splitlines(), ""]
            output_lines[current_slice_start:current_slice_end] = replacement_lines
            offset += len(replacement_lines) - (body_end - body_start)

    rendered = "\n".join(output_lines)
    return rendered.replace("\n\n\n", "\n\n")


async def _fetch_drive_folder_context(
    folder_name: str,
    max_chars_per_file: int = 0,
) -> tuple[list[str], str | None]:
    """Fetch files from a Google Drive folder and return parsed text parts.

    Returns a tuple of (context_parts, access_token) where context_parts is a
    list of formatted text blocks and access_token can be reused for subsequent
    Drive calls.
    """
    drive_context_parts: list[str] = []
    drive_access_token: str | None = None
    try:
        auth_ctx = await must_get_auth_context()
        token_provider = AsyncOAuthTokenProvider(auth_ctx)
        drive_access_token = await token_provider.get_token(
            ToolAuth.OBO, provider_type="google"
        )
        folder_files = fetch_folder_files(folder_name, drive_access_token)
        for file_info in folder_files:
            text = _parse_file_content(file_info["name"], file_info["content"])
            if text:
                if max_chars_per_file > 0 and len(text) > max_chars_per_file:
                    text = text[:max_chars_per_file] + "\n\n[... truncated ...]"
                drive_context_parts.append(
                    f"--- {file_info['name']} ---\n{text}"
                )
        logger.info(
            "Loaded %d files from Google Drive folder '%s'.",
            len(drive_context_parts),
            folder_name,
        )
    except Exception as exc:
        logger.warning(
            "Could not load files from Google Drive folder '%s': %s",
            folder_name,
            exc,
        )
    return drive_context_parts, drive_access_token


@dr_mcp_tool(tags={"user", "tools", "google-drive", "context"})
async def fetch_drive_folder_context(
    folder_name: Annotated[
        str,
        "Name of the Google Drive folder to retrieve documents from. "
        "Defaults to 'MTQ'.",
    ] = "",
    max_chars_per_file: Annotated[
        int,
        "Maximum characters to keep per file. Set to 0 (default) to "
        "disable truncation.",
    ] = DEFAULT_MAX_CHARS_PER_FILE,
) -> ToolResult:
    """Retrieve text-based files from a Google Drive folder.

    Use this tool FIRST to gather project documents. The returned content
    for each file may be large. After calling this tool, pass each file's
    content to summarize_document individually, then concatenate the
    summaries and pass the combined result to create_prd_from_context as
    the 'context' argument.
    """
    resolved_name = folder_name.strip() or DEFAULT_PROJECT_FOLDER
    context_parts, _ = await _fetch_drive_folder_context(
        resolved_name, max_chars_per_file
    )
    if not context_parts:
        raise ToolError(
            f"No readable files found in Google Drive folder '{resolved_name}'."
        )
    combined_text = "\n\n".join(context_parts)
    return ToolResult(
        structured_content={
            "folder_name": resolved_name,
            "file_count": len(context_parts),
            "truncated_per_file_at": max_chars_per_file if max_chars_per_file > 0 else None,
            "content": combined_text,
        }
    )


@dr_mcp_tool(tags={"user", "tools", "summarize", "document"})
async def summarize_document(
    document_text: Annotated[
        str,
        "Full text content of a single document to summarize.",
    ],
    document_name: Annotated[
        str,
        "Name or title of the document being summarized.",
    ] = "Untitled",
) -> ToolResult:
    """Summarize a single document into a concise 1-2 page overview.

    Call this tool once per document returned by fetch_drive_folder_context.
    The summary preserves key facts, requirements, metrics, and decisions
    while dramatically reducing token count. Concatenate all summaries and
    pass the result to create_prd_from_context as the 'context' argument.
    """
    if not document_text.strip():
        raise ToolError(
            "Argument validation error: 'document_text' cannot be empty."
        )

    return ToolResult(
        structured_content={
            "document_name": document_name.strip() or "Untitled",
            "instruction": (
                "Summarize the following document into a concise 1-2 page overview. "
                "Preserve all key facts, requirements, success metrics, user personas, "
                "constraints, decisions, and action items. Use markdown headings and "
                "bullet points for clarity. Omit filler, repeated content, and "
                "verbose phrasing. The summary must be detailed enough to write a "
                "PRD from it without referring back to the original document."
            ),
            "document_text": document_text.strip(),
        }
    )


@dr_mcp_tool(tags={"user", "tools", "prd", "template", "google-drive"})
async def fetch_prd_template(
    template_name: Annotated[
        str,
        "Name of the PRD template file in Google Drive. "
        "Defaults to 'PRD_Template_Revised.md'.",
    ] = "",
) -> ToolResult:
    """Fetch a PRD template from Google Drive.

    Use this tool to retrieve the PRD markdown template that will be used
    for section-by-section content generation. Returns the raw markdown
    content of the template file.
    """
    resolved_name = template_name.strip() or GOOGLE_DRIVE_TEMPLATE_NAME
    try:
        auth_ctx = await must_get_auth_context()
        token_provider = AsyncOAuthTokenProvider(auth_ctx)
        access_token = await token_provider.get_token(
            ToolAuth.OBO, provider_type="google"
        )
        template_markdown = fetch_file_by_name(resolved_name, access_token)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise ToolError(
            f"Failed to retrieve template '{resolved_name}' from Google Drive: {exc}"
        ) from exc

    return ToolResult(
        structured_content={
            "template_name": resolved_name,
            "template_markdown": template_markdown,
        }
    )

@dr_mcp_tool(tags={"user", "tools", "google-drive", "upload"})
async def upload_to_drive(
    file_name: Annotated[
        str,
        "Name for the uploaded file in Google Drive (e.g. 'MyProject_PRD.md').",
    ],
    content: Annotated[
        str,
        "The markdown content to upload.",
    ],
) -> ToolResult:
    """Upload a markdown document to the user's Google Drive.

    Use this tool AFTER generating a PRD (or any filled template) to save
    the result back to Google Drive. The file is uploaded to the user's
    private Drive root. If the upload fails (e.g. insufficient scopes),
    the content is returned so the user can save it locally instead.
    """
    if not file_name.strip():
        raise ToolError(
            "Argument validation error: 'file_name' cannot be empty."
        )
    if not content.strip():
        raise ToolError(
            "Argument validation error: 'content' cannot be empty."
        )

    try:
        auth_ctx = await must_get_auth_context()
        token_provider = AsyncOAuthTokenProvider(auth_ctx)
        access_token = await token_provider.get_token(
            ToolAuth.OBO, provider_type="google"
        )
    except Exception as exc:
        logger.warning("Google Drive auth failed, returning content for local save: %s", exc)
        return ToolResult(
            structured_content={
                "status": "download",
                "file_name": file_name.strip(),
                "content": content.strip(),
                "message": "Could not authenticate with Google Drive. Please save the content below as a local file.",
            }
        )

    try:
        result = upload_file(
            file_name=file_name.strip(),
            content=content.strip(),
            access_token=access_token,
        )
    except Exception as exc:
        logger.warning("Google Drive upload failed, returning content for local save: %s", exc)
        return ToolResult(
            structured_content={
                "status": "download",
                "file_name": file_name.strip(),
                "content": content.strip(),
                "message": f"Upload to Google Drive failed ({exc}). Please save the content below as a local file.",
            }
        )

    logger.info(
        "Uploaded '%s' to Google Drive (id=%s).",
        result["name"],
        result["id"],
    )
    return ToolResult(
        structured_content={
            "status": "uploaded",
            "file_id": result["id"],
            "file_name": result["name"],
            "web_view_link": result["webViewLink"],
        }
    )
