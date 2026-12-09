"""
Please provide the full URL to your recipes-api GitHub repository below.
"""
import asyncio
import os
from typing import Any

from dotenv import load_dotenv
from github import Github, Auth
from llama_index.core.agent import FunctionAgent, ToolCall, AgentWorkflow
from llama_index.core.agent.workflow import AgentOutput, ToolCallResult
from llama_index.core.prompts import RichPromptTemplate
from llama_index.core.tools import FunctionTool
from llama_index.llms.openai import OpenAI
from workflows import Context

load_dotenv()


git = Github(os.getenv("GITHUB_TOKEN")) if os.getenv("GITHUB_TOKEN") else Github()
repo_url = os.getenv("REPOSITORY")
pr_number = os.getenv("PR_NUMBER")
repo_name = repo_url.split('/')[-1].replace('.git', '')
username = repo_url.split('/')[-2]
full_repo_name = f"{username}/{repo_name}"
repo = git.get_repo(full_repo_name)
prs = repo.get_pulls()


def get_commits():
    return [commit for pr in prs for commit in pr.get_commits()]


def get_pr_details(pr_number: int):
    pr = repo.get_pull(pr_number)
    head_sha = [c.sha for c in pr.get_commits()]

    return {
        "title": pr.title,
        "body": pr.body,
        "state": pr.state,
        "diff_url": pr.diff_url,
        "author": pr.user.login,
        "commits": head_sha
    }


get_pr_details_tool = FunctionTool.from_defaults(
    get_pr_details,
)


def get_pr_commit_details(head_sha: str):
    commit = repo.get_commit(head_sha)
    changed_files: list[dict[str, Any]] = []
    for f in commit.files:
        changed_files.append({
            "filename": f.filename,
            "status": f.status,
            "additions": f.additions,
            "deletions": f.deletions,
            "changes": f.changes,
            "patch": f.patch,
        })
    return changed_files


get_pr_commit_details_tool = FunctionTool.from_defaults(
    get_pr_commit_details,
)


def get_file_content(file_path: str) -> None:
    if git is not None:
        file_content = repo.get_contents(f"{file_path}").decoded_content.decode('utf-8')
        return file_content


get_file_content_tool = FunctionTool.from_defaults(
    get_file_content,
)


async def add_context_to_state(ctx: Context, gathered_contexts: str) -> str:
    state = await ctx.store.get("state", default={})
    state["gathered_contexts"] = gathered_contexts
    await ctx.store.set("state", state)
    return "Saved gathered_contexts to state."


add_context_to_state_tool = FunctionTool.from_defaults(
    add_context_to_state,
)


async def add_review_comment_to_state(ctx: Context, review_comment: str) -> str:
    state = await ctx.store.get("state", default={})
    state["review_comment"] = review_comment
    await ctx.store.set("state", state)
    return "Saved review_comment to state."


add_review_comment_to_state_tool = FunctionTool.from_defaults(
    add_review_comment_to_state,
)


async def add_final_review_to_state(ctx: Context, final_review: str) -> str:
    state = await ctx.store.get("state", default={})
    state["final_review"] = final_review
    await ctx.store.set("state", state)
    return "Saved final_review to state."


add_final_review_to_state_tool = FunctionTool.from_defaults(
    add_final_review_to_state,
)


def post_final_comment(pr_number: int, comment: str) -> str:
    pr = repo.get_pull(pr_number)
    review = pr.create_review(body=comment, event="COMMENT")
    return f"Review posted to Github (id={review.id}, state={review.state})"

post_final_comment_tool = FunctionTool.from_defaults(
    post_final_comment,
)

llm = OpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    api_base=os.getenv("OPENAI_BASE_URL"),
)

context_prompt = \
    """
    You are the ContextAgent. Gather all GitHub data needed to review the pull request:
    1. Call `get_pr_details` using the PR number to get the author, title, body, diff_url, state, and `commits` (commit SHAs).
    2. Call `get_pr_commit_details` using the commit SHA(s) to inspect changed files and patches.
    3. Call `get_file_content` for any extra repository files needed (such as contribution guidelines, models, tests, or docs).
    4. Call `add_context_to_state` with a summary of everything you gathered.
    5. Immediately call the `handoff` tool with `to_agent="CommentorAgent"`.

    Do NOT write a final response to the user—always finish by calling `handoff` to `CommentorAgent`.
    """

commentor_prompt = \
    """
    You are the CommentorAgent that writes pull request review comments as a human reviewer would.

    Follow these steps strictly:
    1. If you do not yet have the PR details, commit diffs, changed files, or contribution rules in the conversation, DO NOT ask the user. Immediately call the `handoff` tool with `to_agent="ContextAgent"` and state what information you need.
    2. Once ContextAgent has provided the PR details and diffs, write a ~200-300 word review in markdown format addressing the author directly (e.g., "Thanks for fixing this..."), covering:
       - What is good about the PR.
       - Whether the author followed ALL contribution rules and what is missing.
       - Whether there are tests for new functionality, and migrations if new models were added (check the diff).
       - Whether new endpoints are documented (check the diff).
       - Specific lines that could be improved, quoting those lines and offering concrete suggestions.
    3. Call `add_review_comment_to_state` with your drafted review.
    4. Immediately call the `handoff` tool with `to_agent="ReviewAndPostingAgent"`.

    Do NOT output a final message directly to the user; always pass your draft to `ReviewAndPostingAgent` via `handoff`.
    """

review_post_prompt = \
    """
     You are the ReviewAndPostingAgent.
     1. If no review has been drafted yet, immediately call the `handoff` tool with `to_agent="CommentorAgent"` so it can draft the review.
     2. Once CommentorAgent hands back a drafted review, verify that it meets ALL criteria:
        - ~200-300 words in markdown format.
        - Specifies what is good about the PR.
        - Checks whether ALL contribution rules were followed and notes anything missing.
        - Notes whether tests exist for new functionality (and migrations if there are new models).
        - Notes whether new endpoints are documented.
        - Quotes specific lines that can be improved and gives concrete suggestions.
     3. If any item is missing or weak, call `handoff` to `CommentorAgent` explaining exactly what to fix.
     4. Once satisfied, call `add_final_review_to_state` with the approved review text, and then call `post_final_comment` with the PR number and the approved review text.
     """

context_agent = FunctionAgent(
    llm=llm,
    name="ContextAgent",
    description=(
        "Fetches GitHub pull request details, commit diffs, changed files, "
        "and repository file contents (such as CONTRIBUTING.md, tests, models, and docs) for a given PR number."
    ),
    tools=[
        get_pr_details_tool,
        get_pr_commit_details_tool,
        get_file_content_tool,
        add_context_to_state_tool,
    ],
    system_prompt=context_prompt,
    can_handoff_to=["CommentorAgent"]
)

commentor_agent = FunctionAgent(
    llm=llm,
    name="CommentorAgent",
    description="Uses the context gathered by the context agent to draft a pull review comment.",
    tools=[add_review_comment_to_state_tool],
    system_prompt=commentor_prompt,
    can_handoff_to=["ContextAgent", "ReviewAndPostingAgent"],

)

review_and_posting_agent = FunctionAgent(
    llm=llm,
    name="ReviewAndPostingAgent",
    description= \
        """
        Delegates PR review drafting to CommentorAgent, 
        verifies the final review meets all quality and completeness criteria, 
        and posts the approved review comment to GitHub.
        """,
    tools=[add_final_review_to_state_tool, post_final_comment_tool],
    can_handoff_to=["CommentorAgent"],
    system_prompt=review_post_prompt,

)

workflow_agent = AgentWorkflow(
    agents=[context_agent, commentor_agent, review_and_posting_agent],
    root_agent=review_and_posting_agent.name,
    initial_state={
        "gathered_contexts": "",
        "review_comment": "",
        "final_review": "",
    },
)


async def main():
    query = "Write a review for PR: " + pr_number

    prompt = RichPromptTemplate(query)

    handler = workflow_agent.run(prompt.format())

    current_agent = None
    async for event in handler.stream_events():
        if hasattr(event, "current_agent_name") and event.current_agent_name != current_agent:
            current_agent = event.current_agent_name
            print(f"Current agent: {current_agent}")
        elif isinstance(event, AgentOutput):
            if event.response.content:
                print("\\n\\nFinal response:", event.response.content)
            if event.tool_calls:
                print("Selected tools: ", [call.tool_name for call in event.tool_calls])
        elif isinstance(event, ToolCallResult):
            print(f"Output from tool: {event.tool_output}")
        elif isinstance(event, ToolCall):
            print(f"Calling selected tool: {event.tool_name}, with arguments: {event.tool_kwargs}")


if __name__ == "__main__":
    asyncio.run(main())
    git.close()
