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

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastmcp.exceptions import ToolError

from app.tools.user_tools import (
    _extract_text_from_pdf,
    _extract_text_from_pptx,
    _fill_template_sections_from_context,
    _is_structural_line,
    _parse_file_content,
    _parse_markdown_sections,
    _resolve_token,
    create_prd_from_context,
    fetch_drive_folder_context,
    summarize_document,
)

TEST_TEMPLATE = """# **\\[Project Name\\]**

**Prepared by:** \\[Author\\]

**Organization:** \\[Organization\\]

**Date Modified:** \\[Date\\]

### **1. Summary**

\\[Provide a 3–5 sentence summary here.\\]

## Problem
{{problem_statement}}

## Users
{{target_users}}

## Goals
[[business_goals]]

## Non-Goals
{{non_goals}}

## Constraints
{{constraints}}

## Success Metrics
{{success_metrics}}

## Context
{{source_context}}
"""


@pytest.mark.asyncio
async def test_create_prd_from_context_success() -> None:
    result = await create_prd_from_context(
        product_name="Workspace PRD Generator",
        context=(
            "Users need a way to generate PRDs from active conversation context.\n"
            "The output should be markdown and easy to edit."
        ),
        target_users="Product managers\nEngineering leads",
        business_goals="Reduce PRD drafting time\nImprove requirement quality",
        success_metrics="Time to first draft under 5 minutes",
        author="Sienna Brent",
        organization="DataRobot",
        date_modified="2026-03-11",
        template_markdown=TEST_TEMPLATE,
    )

    content = result.structured_content
    assert content is not None
    assert content["product_name"] == "Workspace PRD Generator"
    assert content["author"] == "Sienna Brent"
    assert content["organization"] == "DataRobot"
    assert content["date_modified"] == "2026-03-11"
    assert content["template_source"] == "PRD_Template_Revised.md"
    assert "# **Workspace PRD Generator**" in content["prd_markdown"]
    assert "**Prepared by:** Sienna Brent" in content["prd_markdown"]
    assert "## Context" in content["prd_markdown"]
    assert "- Product managers" in content["prd_markdown"]
    assert "[Provide a 3" not in content["prd_markdown"]


@pytest.mark.asyncio
async def test_create_prd_from_context_infers_problem_statement() -> None:
    result = await create_prd_from_context(
        product_name="Inference Test",
        context="First context line should be used as problem statement.\nExtra details.",
        template_markdown=TEST_TEMPLATE,
    )

    content = result.structured_content
    assert content is not None
    assert (
        content["problem_statement"]
        == "First context line should be used as problem statement."
    )


@pytest.mark.asyncio
async def test_create_prd_from_context_empty_product_name() -> None:
    with pytest.raises(ToolError, match="'product_name' cannot be empty"):
        await create_prd_from_context(
            product_name="  ",
            context="valid context",
            template_markdown=TEST_TEMPLATE,
        )


@pytest.mark.asyncio
async def test_create_prd_from_context_empty_context() -> None:
    with pytest.raises(ToolError, match="'context' cannot be empty"):
        await create_prd_from_context(
            product_name="Valid Name",
            context="  ",
            template_markdown=TEST_TEMPLATE,
        )


@pytest.mark.asyncio
async def test_create_prd_from_context_empty_template_fetches_from_drive() -> None:
    with (
        patch(
            "app.tools.user_tools.must_get_auth_context",
            new_callable=AsyncMock,
            side_effect=RuntimeError("No authorization context available."),
        ),
    ):
        with pytest.raises(ToolError, match="Failed to retrieve template"):
            await create_prd_from_context(
                product_name="Valid Name",
                context="valid context",
                template_markdown=" ",
            )


@pytest.mark.asyncio
async def test_create_prd_fetches_template_from_google_drive() -> None:
    mock_auth_ctx = MagicMock()
    mock_provider = MagicMock()
    mock_provider.get_token = AsyncMock(return_value="fake-access-token")

    with (
        patch(
            "app.tools.user_tools.must_get_auth_context",
            new_callable=AsyncMock,
            return_value=mock_auth_ctx,
        ),
        patch(
            "app.tools.user_tools.AsyncOAuthTokenProvider",
            return_value=mock_provider,
        ),
        patch(
            "app.tools.user_tools.fetch_file_by_name",
            return_value=TEST_TEMPLATE,
        ) as mock_fetch,
    ):
        result = await create_prd_from_context(
            product_name="Auto Fetch Test",
            context="Some context for the PRD.",
        )
        mock_fetch.assert_called_once_with(
            "PRD_Template_Revised.md",
            "fake-access-token",
        )
        content = result.structured_content
        assert content is not None
        assert content["product_name"] == "Auto Fetch Test"


@pytest.mark.asyncio
async def test_create_prd_google_drive_fetch_failure() -> None:
    mock_auth_ctx = MagicMock()
    mock_provider = MagicMock()
    mock_provider.get_token = AsyncMock(return_value="fake-access-token")

    with (
        patch(
            "app.tools.user_tools.must_get_auth_context",
            new_callable=AsyncMock,
            return_value=mock_auth_ctx,
        ),
        patch(
            "app.tools.user_tools.AsyncOAuthTokenProvider",
            return_value=mock_provider,
        ),
        patch(
            "app.tools.user_tools.fetch_file_by_name",
            side_effect=FileNotFoundError("No file named 'PRD_Template_Revised.md'"),
        ),
    ):
        with pytest.raises(ToolError, match="Failed to retrieve template"):
            await create_prd_from_context(
                product_name="Fail Test",
                context="valid context",
            )


@pytest.mark.asyncio
async def test_create_prd_from_context_fills_sections_from_context_headings() -> None:
    template = """## Alpha Overview
[Add alpha content]

## Beta Plan
[Add beta content]
"""
    context = """## Alpha Overview
Alpha section details from current context.

## Beta Plan
Beta section plan details from current context.
"""

    result = await create_prd_from_context(
        product_name="Dynamic Fill",
        context=context,
        template_markdown=template,
    )

    content = result.structured_content
    assert content is not None
    assert "Alpha section details from current context." in content["prd_markdown"]
    assert "Beta section plan details from current context." in content["prd_markdown"]


@pytest.mark.asyncio
async def test_create_prd_requires_context() -> None:
    with pytest.raises(ToolError, match="'context' cannot be empty"):
        await create_prd_from_context(
            product_name="No Context",
            context="  ",
            template_markdown=TEST_TEMPLATE,
        )


def test_parse_file_content_text() -> None:
    assert _parse_file_content("readme.md", b"Hello world") == "Hello world"


def test_parse_file_content_pdf() -> None:
    # Create a minimal valid PDF to test extraction
    import io

    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buf = io.BytesIO()
    writer.write(buf)
    raw = buf.getvalue()
    # Should not raise; blank page yields empty text
    result = _extract_text_from_pdf(raw)
    assert isinstance(result, str)


def test_parse_file_content_pptx() -> None:
    import io

    from pptx import Presentation as PptxPresentation
    from pptx.util import Inches

    prs = PptxPresentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout
    txBox = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(3), Inches(1))
    txBox.text_frame.text = "PPTX test content"
    buf = io.BytesIO()
    prs.save(buf)
    raw = buf.getvalue()
    result = _extract_text_from_pptx(raw)
    assert "PPTX test content" in result


def test_parse_file_content_binary_skipped() -> None:
    result = _parse_file_content("image.png", b"\x89PNG\r\n\x1a\n")
    assert result == ""


@pytest.mark.asyncio
async def test_fetch_drive_folder_context_returns_content() -> None:
    mock_auth_ctx = MagicMock()
    mock_provider = MagicMock()
    mock_provider.get_token = AsyncMock(return_value="fake-access-token")

    folder_files = [
        {"name": "doc1.txt", "content": b"Document one content."},
        {"name": "doc2.md", "content": b"# Document Two\nSome details."},
    ]

    with (
        patch(
            "app.tools.user_tools.must_get_auth_context",
            new_callable=AsyncMock,
            return_value=mock_auth_ctx,
        ),
        patch(
            "app.tools.user_tools.AsyncOAuthTokenProvider",
            return_value=mock_provider,
        ),
        patch(
            "app.tools.user_tools.fetch_folder_files",
            return_value=folder_files,
        ) as mock_folder,
    ):
        result = await fetch_drive_folder_context(folder_name="TestProject")
        mock_folder.assert_called_once_with("TestProject", "fake-access-token")
        content = result.structured_content
        assert content is not None
        assert content["folder_name"] == "TestProject"
        assert content["file_count"] == 2
        assert "Document one content." in content["content"]
        assert "Document Two" in content["content"]


@pytest.mark.asyncio
async def test_fetch_drive_folder_context_defaults_to_mtq() -> None:
    mock_auth_ctx = MagicMock()
    mock_provider = MagicMock()
    mock_provider.get_token = AsyncMock(return_value="fake-access-token")

    folder_files = [
        {"name": "notes.txt", "content": b"Default folder content."},
    ]

    with (
        patch(
            "app.tools.user_tools.must_get_auth_context",
            new_callable=AsyncMock,
            return_value=mock_auth_ctx,
        ),
        patch(
            "app.tools.user_tools.AsyncOAuthTokenProvider",
            return_value=mock_provider,
        ),
        patch(
            "app.tools.user_tools.fetch_folder_files",
            return_value=folder_files,
        ) as mock_folder,
    ):
        result = await fetch_drive_folder_context()
        mock_folder.assert_called_once_with("MTQ", "fake-access-token")
        content = result.structured_content
        assert content is not None
        assert content["folder_name"] == "MTQ"


@pytest.mark.asyncio
async def test_fetch_drive_folder_context_no_files_raises() -> None:
    mock_auth_ctx = MagicMock()
    mock_provider = MagicMock()
    mock_provider.get_token = AsyncMock(return_value="fake-access-token")

    with (
        patch(
            "app.tools.user_tools.must_get_auth_context",
            new_callable=AsyncMock,
            return_value=mock_auth_ctx,
        ),
        patch(
            "app.tools.user_tools.AsyncOAuthTokenProvider",
            return_value=mock_provider,
        ),
        patch(
            "app.tools.user_tools.fetch_folder_files",
            return_value=[],
        ),
    ):
        with pytest.raises(ToolError, match="No readable files found"):
            await fetch_drive_folder_context(folder_name="EmptyFolder")


@pytest.mark.asyncio
async def test_fetch_drive_folder_context_truncates_large_files() -> None:
    mock_auth_ctx = MagicMock()
    mock_provider = MagicMock()
    mock_provider.get_token = AsyncMock(return_value="fake-access-token")

    large_content = b"A" * 50000
    folder_files = [
        {"name": "big.txt", "content": large_content},
        {"name": "small.txt", "content": b"Small file."},
    ]

    with (
        patch(
            "app.tools.user_tools.must_get_auth_context",
            new_callable=AsyncMock,
            return_value=mock_auth_ctx,
        ),
        patch(
            "app.tools.user_tools.AsyncOAuthTokenProvider",
            return_value=mock_provider,
        ),
        patch(
            "app.tools.user_tools.fetch_folder_files",
            return_value=folder_files,
        ),
    ):
        result = await fetch_drive_folder_context(
            folder_name="TestProject", max_chars_per_file=100
        )
        content = result.structured_content
        assert content is not None
        assert content["file_count"] == 2
        assert content["truncated_per_file_at"] == 100
        assert "[... truncated ...]" in content["content"]
        assert "Small file." in content["content"]


@pytest.mark.asyncio
async def test_fetch_drive_folder_context_no_truncation_by_default() -> None:
    mock_auth_ctx = MagicMock()
    mock_provider = MagicMock()
    mock_provider.get_token = AsyncMock(return_value="fake-access-token")

    large_content = b"A" * 50000
    folder_files = [
        {"name": "big.txt", "content": large_content},
    ]

    with (
        patch(
            "app.tools.user_tools.must_get_auth_context",
            new_callable=AsyncMock,
            return_value=mock_auth_ctx,
        ),
        patch(
            "app.tools.user_tools.AsyncOAuthTokenProvider",
            return_value=mock_provider,
        ),
        patch(
            "app.tools.user_tools.fetch_folder_files",
            return_value=folder_files,
        ),
    ):
        result = await fetch_drive_folder_context(folder_name="TestProject")
        content = result.structured_content
        assert content is not None
        assert content["truncated_per_file_at"] is None
        assert "[... truncated ...]" not in content["content"]
        assert len(content["content"]) >= 50000


@pytest.mark.asyncio
async def test_summarize_document_returns_content() -> None:
    result = await summarize_document(
        document_text="This is a full document with requirements and goals.",
        document_name="requirements.pdf",
    )
    content = result.structured_content
    assert content is not None
    assert content["document_name"] == "requirements.pdf"
    assert "instruction" in content
    assert "document_text" in content
    assert "requirements and goals" in content["document_text"]


@pytest.mark.asyncio
async def test_summarize_document_default_name() -> None:
    result = await summarize_document(
        document_text="Some document content here.",
    )
    content = result.structured_content
    assert content is not None
    assert content["document_name"] == "Untitled"


@pytest.mark.asyncio
async def test_summarize_document_empty_text_raises() -> None:
    with pytest.raises(ToolError, match="'document_text' cannot be empty"):
        await summarize_document(document_text="  ")


# ---------------------------------------------------------------------------
# Formatting preservation tests
# ---------------------------------------------------------------------------


def test_parse_markdown_sections_includes_h1() -> None:
    """_parse_markdown_sections should capture # level headings."""
    md = "# Top Level\n\nBody of top level.\n\n## Sub Level\n\nBody of sub.\n"
    sections = _parse_markdown_sections(md)
    assert "Top Level" in sections
    assert "Sub Level" in sections
    assert "Body of top level." in sections["Top Level"]


def test_is_structural_line() -> None:
    assert _is_structural_line("| Col A | Col B |")
    assert _is_structural_line("| :---- | :---- |")
    assert _is_structural_line("---")
    assert _is_structural_line("### Sub Heading")
    assert not _is_structural_line("Regular paragraph text.")
    assert not _is_structural_line("- A bullet point")
    assert not _is_structural_line("[placeholder]")


def test_fill_template_preserves_tables() -> None:
    """Tables in template sections must remain in their original position."""
    template = (
        "## Scorecard\n"
        "\n"
        "| Section | Status |\n"
        "| :---- | :---- |\n"
        "| Summary | Partial |\n"
        "\n"
        "## Details\n"
        "[Add details here]\n"
    )
    context_sections = {
        "Scorecard": "New scorecard content from context.",
        "Details": "Filled detail content from context.",
    }
    result = _fill_template_sections_from_context(template, context_sections, "fallback")
    # Table rows must still be present and intact
    assert "| Section | Status |" in result
    assert "| :---- | :---- |" in result
    assert "| Summary | Partial |" in result
    # Context injected for non-structural section
    assert "Filled detail content from context." in result


def test_fill_template_replaces_placeholder_in_structured_section() -> None:
    """Placeholder lines within structured sections are replaced without
    disturbing surrounding tables or hrules."""
    template = (
        "## Report\n"
        "\n"
        "Guidance text.\n"
        "\n"
        "| Priority | Description |\n"
        "| :---- | :---- |\n"
        "| P0 | TBD |\n"
        "\n"
        "[Fill report content]\n"
        "\n"
        "---\n"
    )
    context_sections = {"Report": "Report body from context."}
    result = _fill_template_sections_from_context(template, context_sections, "fallback")
    # Structural elements preserved
    assert "| Priority | Description |" in result
    assert "| P0 | TBD |" in result
    assert "---" in result
    assert "Guidance text." in result
    # Placeholder replaced
    assert "[Fill report content]" not in result
    assert "Report body from context." in result


def test_resolve_token_subset_matching() -> None:
    """Source keys whose words are all present in the token should match."""
    sources = {"summary": "The product summary text."}
    result = _resolve_token(
        "Provide a 3-5 sentence summary here", sources, "FALLBACK"
    )
    assert result == "The product summary text."


@pytest.mark.asyncio
async def test_create_prd_preserves_heading_levels() -> None:
    """Heading levels from the template should appear intact in the output."""
    template = (
        "# **\\[Project Name\\]**\n"
        "\n"
        "## Overview\n"
        "\n"
        "Overview text.\n"
        "\n"
        "### Sub Section\n"
        "\n"
        "Sub section text.\n"
    )
    result = await create_prd_from_context(
        product_name="HeadingTest",
        context="Some context for the PRD.",
        template_markdown=template,
    )
    md = result.structured_content["prd_markdown"]
    assert "# **HeadingTest**" in md
    assert "## Overview" in md
    assert "### Sub Section" in md


@pytest.mark.asyncio
async def test_create_prd_preserves_tables() -> None:
    """Markdown tables from the template must remain pipe-delimited in output."""
    template = (
        "## Completeness Scorecard\n"
        "\n"
        "| Section | Status | Notes |\n"
        "| :---- | :---- | :---- |\n"
        "| 1. Summary | Partial |  |\n"
        "\n"
        "## Summary\n"
        "\n"
        "\\[Provide summary here.\\]\n"
    )
    result = await create_prd_from_context(
        product_name="TableTest",
        context="## Summary\nA summary of the product.",
        template_markdown=template,
    )
    md = result.structured_content["prd_markdown"]
    # Table intact
    assert "| Section | Status | Notes |" in md
    assert "| :---- | :---- | :---- |" in md
    assert "| 1. Summary | Partial |  |" in md
