"""
pubmed_utils.py

Deterministic, testable functions for interacting with PubMed via NCBI's
E-utilities API. No LLM logic here on purpose -- these are the "tools"
the agent will later call, and they need to work reliably on their own
before anything autonomous is layered on top.

API docs: https://www.ncbi.nlm.nih.gov/books/NBK25501/
No API key required for low request volumes (NCBI asks for an email/tool
name in the ideal case -- see EMAIL below).
"""

import time
import xml.etree.ElementTree as ET

import requests

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# NCBI asks that you identify yourself so they can contact you if your
# usage causes problems. Not required, but good practice.
TOOL_NAME = "lit-review-agent"
EMAIL = "your_email@example.com"  # replace with your own email


def search_papers(query: str, max_results: int = 20) -> list[str]:
    """
    Search PubMed for a query string and return a list of PMIDs
    (PubMed IDs). This is a plain keyword search -- no ranking logic
    beyond whatever PubMed's own relevance sort gives us.

    Args:
        query: search terms, e.g. "CRISPR delivery solid tumors"
        max_results: how many PMIDs to return (PubMed default sort
            is "most recent" unless sort=relevance is passed)

    Returns:
        List of PMID strings, e.g. ["38291234", "38187765", ...]
    """
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
        "tool": TOOL_NAME,
        "email": EMAIL,
    }

    response = requests.get(f"{BASE_URL}/esearch.fcgi", params=params, timeout=15)
    response.raise_for_status()
    data = response.json()

    pmids = data.get("esearchresult", {}).get("idlist", [])
    return pmids


def fetch_abstract(pmid: str) -> dict:
    """
    Fetch title, abstract, authors, journal, and year for a single PMID.

    Args:
        pmid: a PubMed ID string, e.g. "38291234"

    Returns:
        dict with keys: pmid, title, abstract, authors, journal, year
        Any field that couldn't be parsed is returned as an empty string
        (or empty list for authors) rather than raising, so a single
        malformed record doesn't crash a batch fetch.
    """
    params = {
        "db": "pubmed",
        "id": pmid,
        "retmode": "xml",
        "tool": TOOL_NAME,
        "email": EMAIL,
    }

    response = requests.get(f"{BASE_URL}/efetch.fcgi", params=params, timeout=15)
    response.raise_for_status()

    root = ET.fromstring(response.text)
    article = root.find(".//PubmedArticle")

    if article is None:
        return {
            "pmid": pmid,
            "title": "",
            "abstract": "",
            "authors": [],
            "journal": "",
            "year": "",
        }

    title_el = article.find(".//ArticleTitle")
    title = title_el.text if title_el is not None and title_el.text else ""

    # Abstracts can have multiple <AbstractText> sections (Background,
    # Methods, Results, etc.) -- join them into one block.
    abstract_parts = [
        el.text for el in article.findall(".//AbstractText") if el.text
    ]
    abstract = " ".join(abstract_parts)

    authors = []
    for author_el in article.findall(".//Author"):
        last = author_el.find("LastName")
        fore = author_el.find("ForeName")
        if last is not None and fore is not None:
            authors.append(f"{fore.text} {last.text}")

    journal_el = article.find(".//Journal/Title")
    journal = journal_el.text if journal_el is not None and journal_el.text else ""

    year_el = article.find(".//PubDate/Year")
    year = year_el.text if year_el is not None and year_el.text else ""

    return {
        "pmid": pmid,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "journal": journal,
        "year": year,
    }


def fetch_abstracts(pmids: list[str], delay: float = 0.34) -> list[dict]:
    """
    Fetch abstracts for multiple PMIDs, one at a time.

    NCBI's rate limit without an API key is 3 requests/second, so we
    sleep ~0.34s between calls to stay under that. If you register for
    an API key later, this can be increased.

    Args:
        pmids: list of PMID strings
        delay: seconds to wait between requests

    Returns:
        List of dicts, same shape as fetch_abstract() output.
    """
    results = []
    for i, pmid in enumerate(pmids):
        results.append(fetch_abstract(pmid))
        if i < len(pmids) - 1:
            time.sleep(delay)
    return results


if __name__ == "__main__":
    # Quick manual smoke test. Run this file directly to sanity-check
    # the two core functions before wiring up anything else.
    test_query = "CRISPR delivery solid tumors"
    print(f"Searching PubMed for: {test_query!r}\n")

    pmids = search_papers(test_query, max_results=5)
    print(f"Found {len(pmids)} PMIDs: {pmids}\n")

    if pmids:
        print(f"Fetching abstract for PMID {pmids[0]}...\n")
        paper = fetch_abstract(pmids[0])
        print(f"Title:   {paper['title']}")
        print(f"Journal: {paper['journal']} ({paper['year']})")
        print(f"Authors: {', '.join(paper['authors'])}")
        print(f"Abstract: {paper['abstract'][:300]}...")