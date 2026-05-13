"""
Domain-Restricted Semantic Search Tool for Smolagents

This tool combines:
1. Domain restriction (only searches within a specific website)
2. Semantic search with Bi-Encoder and Cross-Encoder from Sentence Transformers

Based on: https://medium.com/@laurentkubaski/smolagents-extending-visitwebpagetool-to-implement-semantic-search-with-a-sentence-transformer-cada17e056b4
"""

import re
from smolagents import Tool, DuckDuckGoSearchTool
from sentence_transformers import SentenceTransformer, CrossEncoder
from typing import List
import requests
from bs4 import BeautifulSoup
from markdownify import markdownify
from dataclasses import dataclass


class DomainRestrictedSearchTool(DuckDuckGoSearchTool):
    """
    A search tool that restricts results to a specific domain.
    Automatically prepends 'site:domain.com' to all queries.
    """

    name = "website_restricted_search"
    description = """
    Searches for information within a specific website domain.
    Returns a list of relevant page URLs from that domain.
    Use after 'get_prefecture_info' to get the allowed URLs, then apply this tool to search within those URLs for specific information.
    """
    inputs = {
        "allowed_domain": {
            "type": "string",
            "description": "The domain to restrict the search to",
        },
        "query": {"type": "string", "description": "The search query"},
    }

    def __init__(self, allowed_domains: List[str]):
        """
        Initialize the domain-restricted search tool.
        """
        super().__init__()
        self.allowed_domains = allowed_domains

    def forward(self, allowed_domain: str, query: str) -> str:
        """
        Perform a domain-restricted search.
        """
        if allowed_domain not in self.allowed_domains:
            return f"Error: Domain '{allowed_domain}' is not allowed. Allowed domains are: {', '.join(self.allowed_domains)}"
        # Add site: operator to restrict search to the specific domain
        restricted_query = f"site:{allowed_domain} {query}"
        return super().forward(restricted_query)


@dataclass
class ContentNode:
    """
    Represents a hierarchical node in the document structure.
    """

    level: int  # Heading level (0=root, 1=h1, 2=h2, etc.)
    heading: str  # The heading text
    content: str  # The content under this heading
    full_path: str  # Full hierarchical path (e.g., "Intro > Setup > Installation")
    children: List["ContentNode"]  # Child sections

    def get_searchable_text(self) -> str:
        """
        Get the full text for this node including context from headings.
        This helps the semantic search understand the context better.
        """
        if self.heading:
            return f"{self.full_path}\n\n{self.content}"
        return self.content

    def get_formatted_output(self) -> str:
        """
        Get formatted output suitable for returning to the agent.
        """
        if self.heading:
            return f"### {self.full_path}\n\n{self.content}"
        return self.content


class HierarchicalParser:
    """
    Parses HTML/Markdown content into a hierarchical structure.
    """

    def __init__(self):
        self.heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

    def parse_html(self, html: str) -> List[ContentNode]:
        """
        Parse HTML into hierarchical structure using BeautifulSoup.
        This gives better results than regex parsing of markdown.
        """
        soup = BeautifulSoup(html, "html.parser")

        # Remove script and style elements
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()

        # Extract the main content area if possible
        main_content = (
            soup.find("main") or soup.find("article") or soup.find("body") or soup
        )

        # Build the hierarchy
        nodes = []
        current_path = []
        current_level = 0

        # Process all elements in order
        for element in main_content.find_all(
            ["h1", "h2", "h3", "h4", "h5", "h6", "p", "ul", "ol", "div", "section"]
        ):
            if element.name.startswith("h"):
                # This is a heading
                level = int(element.name[1])
                heading_text = element.get_text(strip=True)

                if not heading_text:
                    continue

                # Update the path
                current_path = current_path[: level - 1] + [heading_text]
                current_level = level

                # Create a node for this section (content will be added later)
                node = ContentNode(
                    level=level,
                    heading=heading_text,
                    content="",
                    full_path=" > ".join(current_path),
                    children=[],
                )
                nodes.append(node)

            elif element.name in ["p", "ul", "ol", "div", "section"]:
                # This is content - add it to the most recent heading
                text = element.get_text(separator="\n", strip=True)

                if text and len(text) > 20:  # Skip very short content
                    if nodes:
                        # Add to the most recent node
                        if nodes[-1].content:
                            nodes[-1].content += "\n\n" + text
                        else:
                            nodes[-1].content = text
                    else:
                        # No heading yet - create a root node
                        node = ContentNode(
                            level=0,
                            heading="",
                            content=text,
                            full_path="Introduction",
                            children=[],
                        )
                        nodes.append(node)

        return nodes

    def parse_markdown(self, markdown: str) -> List[ContentNode]:
        """
        Parse markdown into hierarchical structure.
        Falls back to this if HTML parsing isn't available.
        """
        lines = markdown.split("\n")
        nodes = []
        current_path = []
        current_node = None
        current_content = []

        for line in lines:
            heading_match = self.heading_pattern.match(line)

            if heading_match:
                # Save the previous node if it exists
                if current_node and current_content:
                    current_node.content = "\n".join(current_content).strip()
                    if current_node.content:
                        nodes.append(current_node)

                # Start a new node
                level = len(heading_match.group(1))
                heading = heading_match.group(2).strip()

                # Update path
                current_path = current_path[: level - 1] + [heading]

                current_node = ContentNode(
                    level=level,
                    heading=heading,
                    content="",
                    full_path=" > ".join(current_path),
                    children=[],
                )
                current_content = []

            elif current_node:
                # Add content to current node
                if line.strip():
                    current_content.append(line)
            else:
                # Content before any heading
                if line.strip():
                    if not nodes or nodes[-1].heading != "":
                        # Create a root node for content before first heading
                        intro_node = ContentNode(
                            level=0,
                            heading="",
                            content="",
                            full_path="Introduction",
                            children=[],
                        )
                        nodes.append(intro_node)
                        current_node = intro_node
                        current_content = [line]

        # Don't forget the last node
        if current_node and current_content:
            current_node.content = "\n".join(current_content).strip()
            if current_node.content:
                nodes.append(current_node)

        return nodes

    def chunk_large_nodes(
        self, nodes: List[ContentNode], max_chunk_size: int = 500
    ) -> List[ContentNode]:
        """
        Split large content nodes into smaller chunks while preserving hierarchy.
        This ensures we don't lose relevant content in very long sections.
        """
        chunked_nodes = []

        for node in nodes:
            if len(node.content) <= max_chunk_size:
                chunked_nodes.append(node)
            else:
                # Split large content into paragraphs
                paragraphs = node.content.split("\n\n")
                current_chunk = []
                current_size = 0
                chunk_num = 1

                for para in paragraphs:
                    para_size = len(para)

                    if current_size + para_size > max_chunk_size and current_chunk:
                        # Save current chunk
                        chunk_node = ContentNode(
                            level=node.level,
                            heading=node.heading,
                            content="\n\n".join(current_chunk),
                            full_path=f"{node.full_path} (part {chunk_num})",
                            children=[],
                        )
                        chunked_nodes.append(chunk_node)

                        # Start new chunk
                        current_chunk = [para]
                        current_size = para_size
                        chunk_num += 1
                    else:
                        current_chunk.append(para)
                        current_size += para_size

                # Don't forget the last chunk
                if current_chunk:
                    chunk_node = ContentNode(
                        level=node.level,
                        heading=node.heading,
                        content="\n\n".join(current_chunk),
                        full_path=(
                            f"{node.full_path} (part {chunk_num})"
                            if chunk_num > 1
                            else node.full_path
                        ),
                        children=[],
                    )
                    chunked_nodes.append(chunk_node)

        return chunked_nodes


class HierarchicalSemanticVisitWebpageTool(Tool):
    """
    Enhanced version of VisitWebpageTool that uses hierarchical parsing for semantic search.

    Instead of splitting content into individual sentences, this:
    1. Parses the document into a hierarchical structure (sections, subsections)
    2. Preserves heading context and relationships
    3. Performs semantic search on structured content blocks
    4. Returns relevant sections with their full hierarchical context
    """

    name = "hierarchical_semantic_visit_webpage"
    description = """
    Visits a webpage and extracts semantically relevant content using hierarchical parsing.
    Maintains document structure (headings, sections) for better context understanding.
    Use after 'domain_restricted_search' to extract relevant URLs, then apply this tool to visit those pages and extract specific information while preserving the document's hierarchical structure.
    Be very careful to provide the exact same URL as retrieved by the domain_restricted_search tool, otherwise the tool will not be able to find the page and will return an error.
    """

    inputs = {
        "url": {"type": "string", "description": "The URL of the webpage to visit"},
        "query": {
            "type": "string",
            "description": "The search query to find relevant content",
        },
    }
    output_type = "string"

    def __init__(
        self,
        bi_encoder_top_k: int = 15,
        cross_encoder_top_k: int = 5,
        max_chunk_size: int = 500,
        use_html_parsing: bool = True,
    ):
        """
        Initialize the hierarchical semantic webpage visitor.

        Args:
            bi_encoder_top_k: Number of content blocks to retrieve from bi-encoder
            cross_encoder_top_k: Number of blocks to keep after re-ranking
            max_chunk_size: Maximum characters per content chunk
            use_html_parsing: If True, parse HTML structure; if False, use markdown
        """
        super().__init__()

        # Initialize the sentence transformer models
        self.bi_encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

        self.bi_encoder_top_k = bi_encoder_top_k
        self.cross_encoder_top_k = cross_encoder_top_k
        self.max_chunk_size = max_chunk_size
        self.use_html_parsing = use_html_parsing

        self.parser = HierarchicalParser()

    def parse_content(self, html: str, url: str) -> List[ContentNode]:
        """
        Parse HTML content into hierarchical structure.

        Args:
            html: Raw HTML content
            url: URL of the page (for debugging)

        Returns:
            List of ContentNode objects representing the document structure
        """
        try:
            if self.use_html_parsing:
                nodes = self.parser.parse_html(html)
            else:
                # Convert to markdown first, then parse
                markdown = markdownify(html)
                nodes = self.parser.parse_markdown(markdown)

            # Chunk large nodes
            nodes = self.parser.chunk_large_nodes(nodes, self.max_chunk_size)

            # Filter out empty nodes
            nodes = [n for n in nodes if n.content.strip()]

            return nodes

        except Exception as e:
            print(f"Error parsing content: {e}")
            # Fallback to markdown parsing
            markdown = markdownify(html)
            nodes = self.parser.parse_markdown(markdown)
            nodes = self.parser.chunk_large_nodes(nodes, self.max_chunk_size)
            return [n for n in nodes if n.content.strip()]

    def apply_bi_encoder(
        self, query: str, nodes: List[ContentNode]
    ) -> List[ContentNode]:
        """
        Use Bi-Encoder to find the most semantically similar content blocks.

        Args:
            query: The search query
            nodes: List of ContentNode objects to search through

        Returns:
            Top-k most similar content blocks
        """
        if not nodes:
            return []

        # Get searchable text from each node (includes hierarchical context)
        searchable_texts = [node.get_searchable_text() for node in nodes]

        # Encode all content blocks and the query
        node_embeddings = self.bi_encoder.encode(
            searchable_texts, convert_to_tensor=True
        )
        query_embedding = self.bi_encoder.encode(query, convert_to_tensor=True)

        # Calculate similarity scores
        similarities = self.bi_encoder.similarity(query_embedding, node_embeddings)

        # Get top-k results
        top_k = min(self.bi_encoder_top_k, len(nodes))
        top_results = similarities.topk(k=top_k)

        # Extract the nodes corresponding to top indices
        results = [nodes[idx.item()] for idx in top_results.indices.flatten()]

        return results

    def apply_cross_encoder(
        self, query: str, nodes: List[ContentNode]
    ) -> List[ContentNode]:
        """
        Use Cross-Encoder to re-rank the results from Bi-Encoder.

        Args:
            query: The search query
            nodes: List of candidate ContentNode objects from bi-encoder

        Returns:
            Re-ranked top content blocks
        """
        if not nodes:
            return []

        # Get searchable text for ranking
        searchable_texts = [node.get_searchable_text() for node in nodes]

        # Re-rank using cross-encoder
        top_k = min(self.cross_encoder_top_k, len(nodes))
        ranks = self.cross_encoder.rank(
            query, searchable_texts, return_documents=False, top_k=top_k
        )

        # Extract the re-ranked nodes
        reranked_nodes = [nodes[rank["corpus_id"]] for rank in ranks]

        return reranked_nodes

    def format_results(self, nodes: List[ContentNode]) -> str:
        """
        Format the results for output, preserving hierarchical structure.

        Args:
            nodes: List of ContentNode objects to format

        Returns:
            Formatted string with hierarchical context
        """
        if not nodes:
            return "No relevant content found."

        results = []
        for node in nodes:
            results.append(node.get_formatted_output())

        return "\n\n---\n\n".join(results)

    def forward(self, url: str, query: str) -> str:
        """
        Main pipeline: fetch webpage, parse hierarchically, extract relevant content.

        Args:
            url: The URL to visit
            query: What to search for on the page

        Returns:
            The most relevant content blocks with hierarchical context
        """
        try:
            # Fetch the webpage
            response = requests.get(url, timeout=20)
            response.raise_for_status()

            # Parse into hierarchical structure
            nodes = self.parse_content(response.text, url)

            if not nodes:
                return "No content could be parsed from the page."

            print(f"[DEBUG] Parsed {len(nodes)} content blocks from the page")

            # Apply the two-step semantic search pipeline
            # Step 1: Bi-Encoder (fast retrieval)
            candidate_nodes = self.apply_bi_encoder(query, nodes)
            print(f"[DEBUG] Bi-encoder selected {len(candidate_nodes)} candidates")

            # Step 2: Cross-Encoder (accurate re-ranking)
            final_nodes = self.apply_cross_encoder(query, candidate_nodes)
            print(
                f"[DEBUG] Cross-encoder re-ranked to {len(final_nodes)} final results"
            )

            # Format and return results
            return self.format_results(final_nodes)

        except Exception as e:
            return f"Error visiting webpage: {str(e)}"
