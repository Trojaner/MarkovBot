"""Embedding-based features: semantic search, topic impersonation, style
matching and topic overviews on top of the imported message history."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..bot import MarkovBot


def setup(bot: "MarkovBot") -> None:
    from . import commands, impersonate_topic, search, topics, whosaidit

    bot.add_cog(commands.SemanticCog(bot))
    bot.add_cog(impersonate_topic.TopicImpersonateCog(bot))
    bot.add_cog(search.SearchCog(bot))
    bot.add_cog(whosaidit.StyleCog(bot))
    bot.add_cog(topics.TopicsCog(bot))
