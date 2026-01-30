"""Tests for subagent transcript generation."""

import json
import tempfile
from pathlib import Path

import pytest

from claude_code_transcripts import (
    find_subagents,
    generate_html,
)


@pytest.fixture
def sample_session_with_subagents(tmp_path):
    """Create a mock session file structure with subagents."""
    # Create main session file
    session_id = "714fa321-e7b3-4395-a89f-844a69cba851"
    session_file = tmp_path / f"{session_id}.jsonl"

    # Write minimal session data
    with open(session_file, "w") as f:
        f.write(json.dumps({
            "type": "user",
            "sessionId": session_id,
            "message": {"role": "user", "content": "hi"}
        }) + "\n")
        f.write(json.dumps({
            "type": "assistant",
            "sessionId": session_id,
            "message": {"role": "assistant", "content": [{"type": "text", "text": "Hello!"}]}
        }) + "\n")

    # Create subagents directory structure
    subagent_dir = tmp_path / session_id / "subagents"
    subagent_dir.mkdir(parents=True)

    # Create subagent files
    agent_ids = ["a0df4b9", "a14148a", "a3412fa"]
    for agent_id in agent_ids:
        subagent_file = subagent_dir / f"agent-{agent_id}.jsonl"
        with open(subagent_file, "w") as f:
            f.write(json.dumps({
                "type": "user",
                "agentId": agent_id,
                "sessionId": session_id,
                "slug": "test-subagent",
                "message": {"role": "user", "content": "Extract data for patient X"}
            }) + "\n")
            f.write(json.dumps({
                "type": "assistant",
                "agentId": agent_id,
                "sessionId": session_id,
                "message": {"role": "assistant", "content": [{"type": "text", "text": "Processing..."}]}
            }) + "\n")

    return session_file, agent_ids


@pytest.fixture
def sample_session_without_subagents(tmp_path):
    """Create a mock session file without subagents."""
    session_id = "simple-session-123"
    session_file = tmp_path / f"{session_id}.jsonl"

    with open(session_file, "w") as f:
        f.write(json.dumps({
            "type": "user",
            "sessionId": session_id,
            "message": {"role": "user", "content": "simple task"}
        }) + "\n")

    return session_file


class TestFindSubagents:
    """Tests for detecting and listing subagent files."""

    def test_finds_subagent_files(self, sample_session_with_subagents):
        """Test that we can find all subagent JSONL files."""
        session_file, expected_agent_ids = sample_session_with_subagents

        subagents = find_subagents(session_file)

        # Should find 3 subagent files
        assert len(subagents) == 3

        # All should be Path objects
        assert all(isinstance(s, Path) for s in subagents)

        # Should have correct filenames
        agent_ids = {s.stem.replace("agent-", "") for s in subagents}
        assert agent_ids == set(expected_agent_ids)

    def test_returns_empty_list_when_no_subagents(self, sample_session_without_subagents):
        """Test that sessions without subagents return empty list."""
        session_file = sample_session_without_subagents

        subagents = find_subagents(session_file)

        assert subagents == []

    def test_handles_nonexistent_session(self, tmp_path):
        """Test that nonexistent session files return empty list."""
        nonexistent = tmp_path / "does-not-exist.jsonl"

        subagents = find_subagents(nonexistent)

        assert subagents == []

    def test_subagent_files_are_sorted(self, sample_session_with_subagents):
        """Test that subagent files are returned in sorted order."""
        session_file, _ = sample_session_with_subagents

        subagents = find_subagents(session_file)

        # Extract agent IDs
        agent_ids = [s.stem.replace("agent-", "") for s in subagents]

        # Should be sorted alphabetically
        assert agent_ids == sorted(agent_ids)


class TestGenerateHtmlWithSubagents:
    """Tests for generating HTML that includes subagent transcripts."""

    def test_generates_subagent_directories(self, sample_session_with_subagents):
        """Test that subagent HTML is generated in separate directories."""
        session_file, expected_agent_ids = sample_session_with_subagents

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            generate_html(session_file, output_dir)

            # Should create subagents directory
            subagents_dir = output_dir / "subagents"
            assert subagents_dir.exists()
            assert subagents_dir.is_dir()

            # Should create a directory for each subagent
            for agent_id in expected_agent_ids:
                agent_dir = subagents_dir / f"agent-{agent_id}"
                assert agent_dir.exists(), f"Missing directory for agent-{agent_id}"

    def test_generates_subagent_html_files(self, sample_session_with_subagents):
        """Test that each subagent gets its own index.html."""
        session_file, expected_agent_ids = sample_session_with_subagents

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            generate_html(session_file, output_dir)

            # Each subagent should have index.html and page files
            for agent_id in expected_agent_ids:
                agent_dir = output_dir / "subagents" / f"agent-{agent_id}"
                index_file = agent_dir / "index.html"
                assert index_file.exists(), f"Missing index.html for agent-{agent_id}"

                # Should also have at least page-001.html
                page_file = agent_dir / "page-001.html"
                assert page_file.exists(), f"Missing page-001.html for agent-{agent_id}"

    def test_main_index_lists_subagents(self, sample_session_with_subagents):
        """Test that main index.html includes links to subagents."""
        session_file, expected_agent_ids = sample_session_with_subagents

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            generate_html(session_file, output_dir)

            index_html = (output_dir / "index.html").read_text()

            # Should mention subagents in some way
            assert "subagent" in index_html.lower()

            # Should have links to subagent directories
            for agent_id in expected_agent_ids:
                assert f"agent-{agent_id}" in index_html

    def test_no_subagent_directory_when_none_exist(self, sample_session_without_subagents):
        """Test that sessions without subagents don't create subagent directory."""
        session_file = sample_session_without_subagents

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            generate_html(session_file, output_dir)

            # Should NOT create subagents directory
            subagents_dir = output_dir / "subagents"
            assert not subagents_dir.exists()


class TestSubagentNavigation:
    """Tests for navigation between main session and subagents."""

    def test_main_index_shows_subagents_section(self, sample_session_with_subagents):
        """Test that main index includes a Subagents section with links."""
        session_file, expected_agent_ids = sample_session_with_subagents

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            generate_html(session_file, output_dir)

            index_html = (output_dir / "index.html").read_text()

            # Should have a Subagents section header
            assert "Subagents" in index_html or "subagents" in index_html.lower()

            # Should have links to each subagent
            for agent_id in expected_agent_ids:
                # Look for link to subagent directory
                assert f"subagents/agent-{agent_id}" in index_html

    def test_main_index_shows_subagent_count(self, sample_session_with_subagents):
        """Test that main index displays count of subagents."""
        session_file, expected_agent_ids = sample_session_with_subagents

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            generate_html(session_file, output_dir)

            index_html = (output_dir / "index.html").read_text()

            # Should mention "3 subagents" or similar
            assert "3" in index_html  # The count

    def test_subagent_index_has_breadcrumb(self, sample_session_with_subagents):
        """Test that subagent index pages have breadcrumb navigation."""
        session_file, expected_agent_ids = sample_session_with_subagents

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            generate_html(session_file, output_dir)

            # Check first subagent
            agent_id = expected_agent_ids[0]
            subagent_index = (output_dir / "subagents" / f"agent-{agent_id}" / "index.html").read_text()

            # Should have link back to main session (two levels up)
            assert "../../index.html" in subagent_index

            # Should indicate this is a subagent
            assert agent_id in subagent_index

    def test_subagent_pages_have_breadcrumb(self, sample_session_with_subagents):
        """Test that subagent page files have breadcrumb navigation."""
        session_file, expected_agent_ids = sample_session_with_subagents

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            generate_html(session_file, output_dir)

            # Check first subagent's page
            agent_id = expected_agent_ids[0]
            subagent_page = (output_dir / "subagents" / f"agent-{agent_id}" / "page-001.html").read_text()

            # Should have link back to main session
            assert "../../index.html" in subagent_page

    def test_main_index_no_subagents_section_when_none(self, sample_session_without_subagents):
        """Test that sessions without subagents don't show Subagents section."""
        session_file = sample_session_without_subagents

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            generate_html(session_file, output_dir)

            index_html = (output_dir / "index.html").read_text()

            # Should not have subagent-related content
            # (This is a bit loose, but we're checking the section isn't there)
            # If there are no subagents, there shouldn't be "subagents/" links
            assert "subagents/" not in index_html
