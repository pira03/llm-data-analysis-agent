"""
Turn Claude API errors into a clear message for the app and full details
for the terminal. The API key is never included in either.
"""

import os
import sys

import anthropic


def _details(error):
    """Everything useful about the error, as plain text."""
    lines = [f"Error type: {type(error).__name__}"]
    status = getattr(error, "status_code", None)
    if status is not None:
        lines.append(f"Status code: {status}")
    request_id = getattr(error, "request_id", None)
    if request_id:
        lines.append(f"Request id: {request_id}")
    body = getattr(error, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        lines.append(f"API error type: {body['error'].get('type')}")
    lines.append(f"Message: {getattr(error, 'message', None) or error}")
    cause = error.__cause__ or error.__context__
    if cause is not None and isinstance(error, anthropic.APIConnectionError):
        lines.append(f"Underlying cause: {type(cause).__name__}: {cause}")
    text = "\n".join(lines)

    # Never show the key, even if a message happens to contain it.
    key = os.getenv("ANTHROPIC_API_KEY")
    if key and len(key) > 8:
        text = text.replace(key, "[hidden]")
    return text


def _friendly(error):
    """A short, plain message for the person using the app."""
    status = getattr(error, "status_code", None)
    message = str(getattr(error, "message", "") or error).lower()

    if isinstance(error, anthropic.APITimeoutError):
        return "The Claude API took too long to answer. Please try again."
    if isinstance(error, anthropic.APIConnectionError):
        return (
            "The app couldn't reach the Claude API. Check your internet "
            "connection, VPN or firewall."
        )
    if status == 401:
        return "The Claude API key was rejected. Check ANTHROPIC_API_KEY in your .env file."
    if status == 400 and "credit balance" in message:
        return (
            "The Anthropic account is out of credit. Add credit in the "
            "Anthropic Console under Billing."
        )
    if status == 400:
        return "The Claude API rejected the request. See the details below."
    if status == 402:
        return "The Anthropic account needs a payment method or more credit."
    if status == 403:
        return "This API key isn't allowed to do this. Check its workspace in the Anthropic Console."
    if status == 404:
        return "The Claude API didn't recognise the model name. See the details below."
    if status == 429:
        return (
            "The Claude API rate limit or spend limit was reached. Wait a "
            "minute and try again, or check the limits in the Anthropic Console."
        )
    if status == 529:
        return "Claude is overloaded right now. Please try again in a minute."
    if status is not None and status >= 500:
        return "The Claude API had a problem on its side. Please try again in a minute."
    return "The Claude API couldn't answer. See the details below."


def explain_api_error(error):
    """
    Return (message, details) for an Anthropic API error, and print the
    details to the terminal so they show up in the logs too.
    """
    details = _details(error)
    print(f"Claude API call failed.\n{details}", file=sys.stderr, flush=True)
    return _friendly(error), details
