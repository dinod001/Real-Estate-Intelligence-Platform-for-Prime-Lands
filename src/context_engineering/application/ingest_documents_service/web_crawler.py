"""
Web crawler service for extracting content from websites.

Provides:
- PrimeLandsWebCrawler: Playwright-based async crawler for JS-rendered sites
- Content extraction with BeautifulSoup
- Markdown conversion with markdownify
- Polite crawling with depth control and rate limiting
"""

from typing import List, Dict, Any, Set
from collections import deque
import re
import sys
import asyncio
from urllib.parse import urljoin, urlparse

from playwright.async_api import async_playwright
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from langchain_groq import ChatGroq
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate


class PrimeLandsWebCrawler:
    """
    Async web crawler using Playwright for JavaScript-rendered content.
    
    Features:
    - Respects depth limits and exclude patterns
    - Handles SPA/React apps with proper JS rendering waits
    - Extracts clean markdown content
    - Discovers internal links for BFS traversal
    - Polite crawling with configurable delays
    
    Usage:
        crawler = PrimeLandsWebCrawler(
            base_url="https://www.nawaloka.com",
            max_depth=3,
            exclude_patterns=["/login", "/admin"]
        )
        documents = crawler.crawl(start_urls)
    """
    
    def __init__(self, base_url: str, max_depth: int, exclude_patterns: List[str], groq_api_key: str = None):
        self.base_url = base_url
        self.max_depth = max_depth
        self.exclude_patterns = exclude_patterns
        self.visited: Set[str] = set()
        self.documents: List[Dict[str, Any]] = []
        
        # Initialize Groq LLM
        if groq_api_key:
            self.llm = ChatGroq(
                temperature=0,
                model_name="llama-3.1-8b-instant",
                groq_api_key=groq_api_key
            )
        else:
            self.llm = None
    
    def should_crawl(self, url: str) -> bool:
        """Check if URL should be crawled based on rules."""
        if url in self.visited:
            return False
        
        # Must be within base domain
        if not url.startswith(self.base_url):
            return False
        
        # Check exclude patterns
        for pattern in self.exclude_patterns:
            if pattern in url:
                return False
        
        # Skip media files
        if re.search(r'\.(jpg|jpeg|png|gif|pdf|zip|exe)$', url, re.I):
            return False
        
        return True
    
    def extract_content(self, soup: BeautifulSoup, url: str) -> Dict[str, Any]:
        """
        Extract clean content from HTML soup.
        
        Returns dict with:
        - title: Page title
        - headings: List of h1-h4 text
        - content: Clean markdown
        - links: List of internal URLs
        """
        # Remove noise elements
        for element in soup(["script", "style", "nav", "footer", "aside", "noscript", "iframe", "header", "img", "svg", "picture"]):
            element.decompose()
            
        # Specific cleanup for Prime Lands site structure
        for element in soup.find_all("div", class_=re.compile(r'(overlay|toggle_menu|main_navbar|footer_sec|cookie|modal)', re.I)):
            element.decompose()
        
        # Get title
        title = soup.title.string if soup.title else url.split("/")[-1]
        title = title.strip() if title else "Untitled"
        
        # Extract headings
        headings = [h.get_text(strip=True) for h in soup.find_all(['h1', 'h2', 'h3', 'h4'])]
        
        # Extract links
        links = []
        for a in soup.find_all('a', href=True):
            href = a.get('href', '')
            if not href:
                continue
            
            # Make absolute URL
            if href.startswith('/'):
                href = self.base_url + href
            elif not href.startswith('http'):
                href = urljoin(url, href)
            
            # Only include internal links
            if href.startswith(self.base_url):
                # Remove fragments and query params
                href = href.split('#')[0].split('?')[0]
                if href and href != url:
                    links.append(href)
        
        # For Prime Lands, content is in multiple sibling divs, not a single wrapper.
        # Best approach is to convert the cleaned body.
        if soup.body:
            content_md = md(str(soup.body), heading_style="ATX")
        else:
            content_md = md(str(soup), heading_style="ATX")
        
        # Clean up markdown
        content_md = re.sub(r'You need to enable JavaScript.*?\.', '', content_md, flags=re.IGNORECASE)
        content_md = re.sub(r'\n{3,}', '\n\n', content_md)
        content_md = content_md.strip()
        
        # Metadata Extraction Logic
        metadata = {
            "property_id": None, "title": None, "address": None, 
            "price": None, "bedrooms": None, "bathrooms": None, 
            "sqft": None, "amenities": None, "agent": None
        }
        
        # 1. Category Whitelist: ONLY these top-level sections are real estate properties
        whitelist_categories = {"land", "house", "apartment", "portfolio-property", "upcoming-projects"}
        path_parts = [p for p in urlparse(url).path.split('/') if p]
        
        # Check if the URL starts with a valid category
        is_valid_category = path_parts and path_parts[0].lower() in whitelist_categories
        
        # 2. Structural & Failsafe Detection
        h1_title = soup.find("h1", class_="project_name")
        is_prop_page_marker = (
            h1_title or 
            soup.find("h2", string=lambda x: x and "About This" in x) or
            soup.find("h2", string=lambda x: x and "Facilities" in x and x.strip() == "Facilities")
        )
        
        # Failsafe: Deep URLs in whitelisted categories are usually properties
        # (e.g. /house/MY-SLUG/en)
        # We only skip if it's explicitly a listing/category link (e.g. /house/en or /house/city/Colombo/en)
        is_listing_pattern = len(path_parts) <= 2 or any(k in path_parts for k in ["city", "district", "category"])
        
        # FINAL DECISION:
        # Must be in a whitelisted category AND
        # Must NOT be a listing pattern OR it has the specific structural marker
        is_property = is_valid_category and (not is_listing_pattern or is_prop_page_marker)

        if is_property and self.llm:
            print(f"🏠 Extracting metadata for: {url}")
            try:
                llm_response = self._extract_metadata_llm(content_md[:15000]) 
                
                # Normalize LLM response
                if isinstance(llm_response, list):
                    metadata = llm_response[0] if llm_response else {}
                elif isinstance(llm_response, dict):
                    metadata = llm_response
                
                # ID Fallback: Prioritize Ref No found by LLM, then URL slug
                prop_id = metadata.get("property_id")
                if not prop_id or prop_id == "null":
                    # Extract from URL (e.g. /land/MY-ID/en -> MY-ID)
                    if len(path_parts) >= 2:
                        metadata["property_id"] = path_parts[-2] if path_parts[-1] == 'en' else path_parts[-1]
                    print(f"   ℹ️ Used fallback property_id: {metadata.get('property_id')}")

            except Exception as e:
                print(f"⚠️ Metadata extraction failed: {e}")
                metadata = {} 
        else:
             # If it's a property-looking URL but not identified as a property, it's likely a category/listing
             is_category_path = any(k in url.lower() for k in ["land", "house", "apartment", "property"])
             if is_category_path:
                print(f"   ⏭️  Skipped metadata (Listing/Category page): {url}")

        return {
            "title": title,
            "content": content_md,
            "metadata": metadata,  # Add the new metadata field
            "links": list(set(links))
        }

    def _extract_metadata_llm(self, text: str) -> dict:
        """
        Extracts structured property metadata using Groq LLM.
        """
        parser = JsonOutputParser()
        
        prompt = PromptTemplate(
            template="""
            You are a real estate data extractor. Extract the following metadata from the text below.
            Return ONLY a valid JSON object. If a field is not found, set it to null.
            
            Fields to extract:
            Fields to extract:
            - property_id (Look for 'Ref No', 'Reference No', or 'Listing ID'. If not explicitly stated, return null)
            - title
            - address
            - price (Extract numeric value or standardized string like '25 Million')
            - bedrooms (Number)
            - bathrooms (Number)
            - sqft (Number)
            - amenities (List of strings, e.g., ['Pool', 'Garden'])
            - agent (Name or contact info if available)

            Text:
            {text}
            
            Format instructions:
            {format_instructions}
            """,
            input_variables=["text"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        
        chain = prompt | self.llm | parser
        try:
            return chain.invoke({"text": text})
        except Exception as e:
            # Simple retry logic or error handling could go here
            raise e
    
    async def crawl_async(self, start_urls: List[str], request_delay: float = 2.0) -> List[Dict[str, Any]]:
        """
        BFS crawl with Playwright for JS rendering.
        
        Args:
            start_urls: List of seed URLs to start crawling
            request_delay: Seconds to wait between requests (politeness)
        
        Returns:
            List of document dicts with url, title, content, links, depth_level
        """
        queue = deque([(url, 0) for url in start_urls])
        
        async with async_playwright() as p:
            # Launch browser (headless mode)
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            page.set_default_timeout(30000)  # 30 seconds
            
            while queue:
                url, depth = queue.popleft()
                
                if depth > self.max_depth or not self.should_crawl(url):
                    continue
                
                try:
                    print(f"🔍 [{depth}] {url}")
                    self.visited.add(url)
                    
                    # Navigate and wait for page load
                    await page.goto(url, wait_until="domcontentloaded", timeout=60000)
                    
                    # Wait for React/SPA to render
                    try:
                        await page.wait_for_selector("body", timeout=10000)
                        await page.wait_for_timeout(3000)  # Additional wait
                        
                        # Scroll to trigger lazy loading
                        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                        await page.wait_for_timeout(1000)
                    except:
                        # Fallback: just wait longer
                        await page.wait_for_timeout(5000)
                    
                    # Get rendered HTML
                    html = await page.content()
                    soup = BeautifulSoup(html, 'html.parser')
                    
                    # Extract content
                    doc_data = self.extract_content(soup, url)
                    doc_data['url'] = url
                    doc_data['depth_level'] = depth
                    
                    # Only save if content is substantial
                    if len(doc_data['content']) >= 100:
                        self.documents.append(doc_data)
                        print(f"   ✅ Saved ({len(doc_data['content'])} chars, {len(doc_data['links'])} links found)")
                    else:
                        print(f"   ⚠️  Skipped (content too short: {len(doc_data['content'])} chars)")
                    
                    # Add links to queue if depth allows
                    if depth < self.max_depth:
                        links_added = 0
                        for link in doc_data['links']:
                            if link not in self.visited and link not in [item[0] for item in queue]:
                                queue.append((link, depth + 1))
                                links_added += 1
                        if links_added > 0:
                            print(f"   📎 Added {links_added} new URLs to queue (depth {depth + 1})")
                    
                    # Progress update
                    print(f"   📊 Progress: {len(self.documents)} docs saved, {len(self.visited)} visited, {len(queue)} in queue")
                    
                    # Polite delay
                    await asyncio.sleep(request_delay)
                    
                except Exception as e:
                    error_msg = str(e)
                    if "404" in error_msg or "net::ERR_" in error_msg:
                        print(f"   ⚠️  Page not found (404) - skipping")
                    else:
                        print(f"   ❌ Error: {error_msg[:100]}")
                    continue
            
            await browser.close()
        
        return self.documents
    
    def crawl(self, start_urls: List[str], request_delay: float = 2.0) -> List[Dict[str, Any]]:
        """
        Synchronous wrapper for async crawl (for Jupyter compatibility).
        Handles Windows-specific event loop issues (NotImplementedError).
        """
        
        # If we are on Windows and in a environment with a restricted loop (like Jupyter)
        # we run the crawl in a separate thread with its own ProactorEventLoop.
        if sys.platform == 'win32':
            import threading
            from concurrent.futures import ThreadPoolExecutor
            
            def _run_sync():
                # Set policy for this thread
                asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    return loop.run_until_complete(self.crawl_async(start_urls, request_delay))
                finally:
                    loop.close()

            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_run_sync)
                return future.result()
        
        # Non-Windows or clean environment
        try:
            loop = asyncio.get_running_loop()
            import nest_asyncio
            nest_asyncio.apply()
            return loop.run_until_complete(self.crawl_async(start_urls, request_delay))
        except RuntimeError:
            return asyncio.run(self.crawl_async(start_urls, request_delay))


__all__ = ['PrimeLandsWebCrawler']
