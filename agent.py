"""
agent.py

The agentic layer on top of pubmed_utils.py. This is the part that makes
this a "lit review agent" rather than just a PubMed wrapper script:

  - Gemini is given a research question and two tools (search_papers,
    fetch_abstract).
  - Gemini decides, on its own, whether to search, what to search for,
    which results are worth reading in full, and when it has enough
    information to stop and write a final answer.
  - We (the code) never hardcode "always fetch the top 5" -- that
    decision belongs to the model.

Function calling is done MANUALLY here (automatic_function_calling
disabled) rather than letting the SDK auto-execute functions. This is
slightly more code, but it means every tool call is visible, loggable,
and capped -- important for a project you'll want to explain in an
interview, and for keeping a hard ceiling on how many API calls one
research question can burn through.

Setup:
    pip install google-genai
    Set GEMINI_API_KEY as an environment variable (see README)

Usage:
    python agent.py "CRISPR delivery mechanisms in solid tumors"
"""

import os
import sys

from google import genai
from google.genai import types

from pubmed_utils import search_papers, fetch_abstract

MODEL_NAME = "gemini-2.5-flash"
MAX_AGENT_STEPS = 8  # hard ceiling so a confused agent can't loop forever


# ---------------------------------------------------------------------------
# Tool declarations
#
# These describe search_papers() and fetch_abstract() to Gemini in the
# JSON-schema format it expects. The descriptions matter a lot -- they're
# the only information the model has about when to use each tool.
# ---------------------------------------------------------------------------

search_papers_declaration = types.FunctionDeclaration(
    name="search_papers",
    description=(
        "Search PubMed for papers matching a query. Returns a list of "
        "PMIDs (paper IDs), not full content. Use this first to find "
        "candidate papers. You can call this multiple times with "
        "refined search terms if your first search doesn't surface "
        "what you need."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "PubMed search terms, e.g. 'CRISPR delivery solid tumors'",
            },
            "max_results": {
                "type": "integer",
                "description": "How many PMIDs to return. Default 10, keep it small (5-10) unless you have a reason to want more.",
            },
        },
        "required": ["query"],
    },
)

fetch_abstract_declaration = types.FunctionDeclaration(
    name="fetch_abstract",
    description=(
        "Fetch the full title, abstract, authors, journal, and year for "
        "a single paper given its PMID. Use this on PMIDs returned by "
        "search_papers that look relevant based on their position in "
        "the results -- you'll need to fetch a paper's abstract before "
        "you can judge whether it actually answers the research question."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "pmid": {
                "type": "string",
                "description": "The PubMed ID to fetch, e.g. '34077734'",
            },
        },
        "required": ["pmid"],
    },
)

TOOLS = types.Tool(
    function_declarations=[search_papers_declaration, fetch_abstract_declaration]
)

# Maps tool name -> actual Python function, so we can execute whatever
# Gemini decides to call.
AVAILABLE_FUNCTIONS = {
    "search_papers": search_papers,
    "fetch_abstract": fetch_abstract,
}

SYSTEM_INSTRUCTION = """\
You are a literature review research assistant. You have access to two
tools that let you search PubMed and fetch paper abstracts.

Given a research question, your job is to:
1. Search for relevant papers (you may search more than once with
   different terms if your first attempt doesn't find good results)
2. Fetch abstracts for the papers that seem most relevant -- don't
   fetch every result, use judgment about which ones are worth reading
3. Once you've reviewed enough papers to answer the question, STOP
   calling tools and write a final report as plain text

Your final report should be structured markdown with:
- A short summary paragraph answering the research question
- A "Key Papers" section listing each paper you reviewed, with its
  title, year, and a 1-2 sentence note on what it found and why it's
  relevant
- Note any gaps or disagreements between the papers, if you noticed any

Do not fabricate papers, authors, or findings. Only report on what the
tools actually returned to you.
"""


def run_agent(research_question: str) -> str:
    """
    Run the agent loop for a single research question.

    Args:
        research_question: what the user wants researched, e.g.
            "What are the main delivery mechanisms for CRISPR-Cas9
            in solid tumor therapy?"

    Returns:
        The agent's final markdown report as a string.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable not set. "
            "See the setup steps in the README before running this."
        )

    client = genai.Client(api_key=api_key)

    # `contents` holds the full conversation -- the model's tool calls,
    # our tool results, and eventually its final text answer. Gemini
    # needs the whole history each turn since it's stateless between calls.
    contents = [
        types.Content(role="user", parts=[types.Part(text=research_question)])
    ]

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[TOOLS],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    for step in range(1, MAX_AGENT_STEPS + 1):
        print(f"\n--- Agent step {step} ---")

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=config,
        )

        candidate = response.candidates[0]
        contents.append(candidate.content)

        function_calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call is not None
        ]

        if not function_calls:
            # No tool call this turn -- the model decided it's done and
            # gave us its final answer as text. This is the agent's own
            # stopping decision, not something we forced.
            final_text = "".join(
                part.text for part in candidate.content.parts if part.text
            )
            print("Agent finished -- no further tool calls requested.")
            return final_text

        # Execute every tool call the model requested this turn (Gemini
        # can request more than one in parallel) and feed results back.
        response_parts = []
        for call in function_calls:
            func_name = call.name
            func_args = dict(call.args)
            print(f"Agent is calling: {func_name}({func_args})")

            func = AVAILABLE_FUNCTIONS.get(func_name)
            if func is None:
                result = {"error": f"Unknown function: {func_name}"}
            else:
                try:
                    result = func(**func_args)
                except Exception as exc:
                    # Feed the error back to the model rather than
                    # crashing -- Gemini can often route around a bad
                    # PMID or a search that returned nothing.
                    result = {"error": str(exc)}

            response_parts.append(
                types.Part.from_function_response(
                    name=func_name,
                    response={"result": result},
                )
            )

        contents.append(types.Content(role="tool", parts=response_parts))

    return (
        "Agent did not reach a final answer within "
        f"{MAX_AGENT_STEPS} steps. Consider narrowing the research "
        "question or increasing MAX_AGENT_STEPS."
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = "What are the main delivery mechanisms for CRISPR-Cas9 in solid tumor therapy?"

    print(f"Research question: {question}")

    report = run_agent(question)

    print("\n" + "=" * 70)
    print("FINAL REPORT")
    print("=" * 70)
    print(report)

    with open("report.md", "w", encoding="utf-8") as f:
        f.write(report)
    print("\nSaved to report.md")