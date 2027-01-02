"""The Telegram and Slack handlers that search, with OpenSearch mocked."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from src.schemas.api.ask import AskResponse
from src.services.slack.bot import SlackBot
from src.services.telegram.bot import TelegramBot

CACHED = AskResponse(query="q", answer="from cache", sources=[], chunks_used=1, search_mode="hybrid")
# Eight hits over six papers: the handlers list each paper once and stop at five.
MANY = [{"arxiv_id": f"2501.0000{i}", "title": f"Paper {i}"} for i in (1, 1, 2, 3, 4, 5, 6, 6)]


@pytest.fixture
def services(opensearch, embeddings):
    ollama = AsyncMock()
    ollama.generate.return_value = {"response": "An answer"}
    cache = AsyncMock()
    cache.find_cached_response.return_value = None
    return {"opensearch_client": opensearch, "embeddings_client": embeddings, "ollama_client": ollama, "cache_client": cache}


@pytest.fixture(params=["telegram", "slack"])
def bot(request, services):
    """Each bot behind the same two calls: search(text) and ask(text), both returning the replies."""
    if request.param == "telegram":
        telegram = TelegramBot(bot_token="t", **services)

        async def run(handler, text, args):
            update = MagicMock()
            update.message.text = text
            update.message.reply_text = AsyncMock()
            update.message.chat.send_action = AsyncMock()
            await handler(update, MagicMock(args=args))
            return [call.args[0] for call in update.message.reply_text.await_args_list]

        telegram.search = lambda text: run(telegram._search_command, text, text.split())
        telegram.ask = lambda text: run(telegram._handle_question, text, [])
        return telegram

    slack = SlackBot(bot_token="b", app_token="a", **services)

    async def search(text):
        respond = AsyncMock()
        await slack._search_command(ack=AsyncMock(), respond=respond, command={"text": text})
        return [call.args[0] for call in respond.await_args_list]

    async def ask(text):
        say = AsyncMock()
        await slack._handle_question({"text": text}, say)
        return [call.args[0] for call in say.await_args_list]

    slack.search, slack.ask = search, ask
    return slack


async def test_search_lists_at_most_five_distinct_papers(bot):
    bot.opensearch.search_unified.return_value = {"hits": MANY}

    [reply] = await bot.search("attention")

    assert "Found 5 papers" in reply and "Paper 5" in reply and "Paper 6" not in reply


async def test_search_usage_no_hits_and_errors(bot):
    assert "Usage" in (await bot.search(""))[0]

    bot.opensearch.search_unified.return_value = {"hits": []}
    assert "No papers found" in (await bot.search("x"))[0]

    bot.opensearch.search_unified.side_effect = RuntimeError("boom")
    assert "Search failed: boom" in (await bot.search("x"))[0]


async def test_question_is_answered_from_hits_and_cached(bot):
    [reply] = await bot.ask("What is attention?")

    assert "An answer" in reply and "https://arxiv.org/abs/2501.00001" in reply
    bot.cache.store_response.assert_awaited_once()


async def test_question_uses_the_cache(bot):
    bot.cache.find_cached_response.return_value = CACHED

    assert "from cache" in (await bot.ask("q"))[0]
    bot.opensearch.search_unified.assert_not_called()


async def test_question_degrades_to_bm25_without_embeddings_or_cache(bot):
    bot.embeddings.embed_query.side_effect = RuntimeError("ollama down")
    bot.cache.find_cached_response.side_effect = RuntimeError("redis down")
    bot.cache.store_response.side_effect = RuntimeError("redis down")

    assert "An answer" in (await bot.ask("q"))[0]
    assert bot.opensearch.search_unified.call_args.kwargs["use_hybrid"] is False


async def test_question_without_hits_and_with_errors(bot):
    bot.opensearch.search_unified.return_value = {"hits": []}
    assert "No relevant papers" in (await bot.ask("q"))[0]

    bot.opensearch.search_unified.side_effect = RuntimeError("boom")
    assert "Error: boom" in (await bot.ask("q"))[0]
